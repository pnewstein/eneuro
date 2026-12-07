"""
Defines the pipeline for adding new markers to the eneuro atlas

1. annotate:
    Use napari-3d-counter to mark landmark eve neurons and neurons of your new
    marker
    check alignment button projects the template landmark eve neurons onto your data using the inverse of the transform
    modify label button can be used to fix a mislabed landmark eve neuron
    this step ends with the accept alignment button which will save your transformed new marker

2. aggragate:
    compare aligned stains of your new marker, grouping cells from different animals into the same type. and give all the new neurons new names
    this step ends with the detect coexpression button

3. merge:
    Update the atlas with the new markers / neurons

there is another command line option for view which simply displays the atlas
"""

from pathlib import Path
from subprocess import run
from warnings import warn
from dataclasses import dataclass
from typing import Collection
import json
import logging
from functools import partial

import pandas as pd
from xform import CMTKtransform
from napari.layers import Points, Image
from napari.layers.utils.string_encoding import DirectStringEncoding
from napari.viewer import Viewer
from napari.utils.misc import in_ipython
import napari
from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QDoubleSpinBox,
    QPushButton,
    QLabel,
    QLineEdit,
    QComboBox,
    QCompleter,
    QListWidget,
    QListWidgetItem,
    QFileDialog,
)
from qtpy.QtCore import Qt, QSortFilterProxyModel
import numpy as np
from skimage.feature import peak_local_max
from napari.utils.events import Event
from napari_3d_counter import Count3D, get_n3d_counter, CellTypeConfig
import scipy.ndimage as ndi
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_COLOR_SEQUENCE = [
    "#ee7733ff",
    "#0077bbff",
    "#33bbeeff",
    "#ee3377ff",
    "#cc3311ff",
    "#009988ff",
    "#ffffffff",
]

@dataclass(frozen=True, slots=True)
class Config:
    root_dir: Path
    segs: list[str]
    landmark_cells: list[str]

    @classmethod
    def get_default(cls):
        return cls(
            root_dir=Path().home() / ".local/share/eneuro-atlas",
            segs=[
                "A1L",
                "A1R",
                "T3L",
                "T3R",
                "T2L",
                "T2R",
            ],
            landmark_cells=["U1", "U2", "U3", "U4", "U5", "pCC", "aCC", "RP2"],
        )

    @classmethod
    def load(cls, path: Path | None = None):
        if path is None:
            path = Path().home() / ".local/share/eneuro-atlas/config.json"
            if not path.exists():
                cls.get_default().save(path)
        data_dict = json.loads(path.read_text())
        data_dict["root_dir"] = Path(data_dict["root_dir"])
        return cls(**data_dict)

    def save(self, path: Path):
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "root_dir": str(self.root_dir),
                    "segs": self.segs,
                    "landmark_cells": self.landmark_cells,
                }
            )
        )

    def get_landmark_names(self):
        return [f"{n}|{s}" for s in self.segs for n in self.landmark_cells]



def validate_name(name: str) -> bool:
    illegal_chars = ["_<>$ "]
    for illegal_char in illegal_chars:
        if illegal_char in name:
            return False
    return True


@dataclass
class Atlas:
    df: pd.DataFrame
    indecies_by_marker: pd.Series
    markers_by_index: pd.Series

    def __repr__(self):
        return (
            f"{self.__class__.__name__}\n"
            f"df = \n{self.df}]\n\n"
            f"indecies_by_marker = \n{self.indecies_by_marker}]\n\n"
            f"markers_by_index = \n{self.markers_by_index}]\n\n"
        )

    @classmethod
    def create(cls, config: Config):
        path = config.root_dir / "atlas.csv"
        df = pd.read_csv(path, index_col=0)
        df["type"], df["seg"] = zip(*(n.split("|") for n in df["name"]))
        code_sets: pd.Series = pd.Series(
            [
                set(composite_code.strip("<$>").split("_"))
                for composite_code in df["codes"]
            ]
        )
        code_sets.index = df.index
        code_names = set.union(*code_sets)
        codes = {
            code_name: set(code_sets.loc[[code_name in c for c in code_sets]].index)
            for code_name in code_names
        }
        return cls(
            df=df, indecies_by_marker=pd.Series(codes), markers_by_index=code_sets
        )

    def filter_by_makers(self, markers: Collection[str]) -> pd.DataFrame:
        """
        Grabs those indecies with all of these markers
        """
        inds = set.intersection(*(self.indecies_by_marker[list(markers)]))
        return self.df.loc[list(inds)]

    def get_markers_expressed_by_any(self, inds: Collection[int]) -> set[str]:
        """
        gets the set of markers on any of these inds
        """
        return set.union(*(self.markers_by_index[list(inds)]))


class ENeuroLauncher(QWidget):
    def __init__(self, viewer: Viewer):
        super().__init__()
        self.viewer = viewer
        layout = QVBoxLayout(self)
        # config row
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Config file:"))
        self.config_path = QLineEdit()
        self.config_path.setText(
            str(Path().home() / ".local/share/eneuro-atlas/config.json")
        )
        self.config_path.setToolTip("Path to the json configuration file")
        path_row.addWidget(self.config_path)
        path_row.addWidget(self.config_path)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self.browse_config)
        path_row.addWidget(browse_btn)
        layout.addLayout(path_row)
        # marker row
        marker_row = QHBoxLayout()
        marker_row.addWidget(QLabel("Marker name:"))
        self.marker_name = QLineEdit()
        self.marker_name.setPlaceholderText("e.g. Nkx6")
        self.marker_name.setToolTip(
            "Short identifier for the marker channel being annotated"
        )
        marker_row.addWidget(self.marker_name)
        layout.addLayout(marker_row)
        # specimen ID
        annotate_row = QHBoxLayout()
        annotate_row.addWidget(QLabel("Specimen id:"))
        self.spec_id = QLineEdit()
        self.spec_id.setToolTip("Short identifier for the specimen being annotated")
        annotate_row.addWidget(self.spec_id)
        layout.addLayout(annotate_row)
        # View Atlas
        view_button = QPushButton("View Atlas")
        view_button.setToolTip("Launch a widget and a points layer to view the atlas")
        view_button.clicked.connect(self.view_atlas)
        layout.addWidget(view_button)
        # annotate_button
        annotate_button = QPushButton("Annotate")
        annotate_button.setToolTip("launch the widget to annotate the landmark cells")
        annotate_button.clicked.connect(self.annotate)
        layout.addWidget(annotate_button)
        # aggragate button
        aggregate_button = QPushButton("Aggregate")
        aggregate_button.clicked.connect(self.aggregate)
        layout.addWidget(aggregate_button)

    def get_config(self) -> Config:
        return Config.load(Path(self.config_path.text()))

    def browse_config(self):
        options = QFileDialog.Options()
        if in_ipython():
            options |= QFileDialog.DontUseNativeDialog
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select config file",
            ".local/share/eneuro-atlas",
            "JSON files (*.json *.json);;All files (*)",
        )
        if path:
            self.config_path.setText(path)

    def aggregate(self):
        if not self.marker_name.text():
            # TEST path raise
            raise ValueError("First set the marker name")
        config = self.get_config()
        marker_dir = config.root_dir / self.marker_name.text()
        if not marker_dir.exists():
            raise ValueError("Marker not found")
        paths = list(marker_dir.glob("*-aligned.csv"))
        if not paths:
            raise ValueError("No aligned data frames found")
        dfs = [pd.read_csv(p) for p in paths]
        try:
            grouped: pd.DataFrame | None = pd.read_csv(marker_dir / "grouped.csv")
        except FileNotFoundError:
            grouped = None
        aggregate(dfs, grouped, self.viewer, DEFAULT_COLOR_SEQUENCE, config, marker_dir.name)

        

    def annotate(self):
        if not any(isinstance(l, Image) for l in self.viewer.layers):
            # TEST path raise
            raise ValueError("First open an image to annotate")
        if not self.marker_name.text():
            # TEST path raise
            raise ValueError("First set the marker name")
        if not any(
            isinstance(w, Count3D) for w in self.viewer.window.dock_widgets.values()
        ):
            # TEST correctly uses current count3d and makes a new one with the right names (by checking that the name shows up in a layer)
            self.viewer.window.add_dock_widget(
                Count3D(
                    self.viewer,
                    [CellTypeConfig("EVE"), CellTypeConfig(self.marker_name.text())],
                )
            )
        self.viewer.window.add_dock_widget(
            AnnotatorWidget(
                self.viewer,
                self.get_config(),
                self.marker_name.text(),
                self.spec_id.text(),
            )
        )

    def view_atlas(self):
        config = self.get_config()
        if self.spec_id.text() and self.marker_name.text():
            self.viewer.window.add_dock_widget(
                AtlasViewer(
                    self.viewer,
                    config,
                    config.root_dir
                    / f"{self.marker_name.text()}/{self.spec_id.text()}-xform",
                )
            )
        else:
            self.viewer.window.add_dock_widget(AtlasViewer(self.viewer, config))


class AtlasViewer(QWidget):
    def __init__(self, viewer: Viewer, config: Config, xform_path: Path | None = None):
        super().__init__()
        self.atlas = Atlas.create(config)
        if xform_path is not None:
            self.atlas.df[["tz", "ty", "tx"]] = inverse_transform(
                xform_path, self.atlas.df
            )[["z", "y", "x"]]
        # TEST make sure these columns are made in the right cicumstances
        self.points = viewer.add_points(
            ndim=3, name="eNeuro Atlas", out_of_slice_display=True
        )
        self.active_markers = set[str]()
        layout = QVBoxLayout(self)
        self.transform_button = QPushButton("Turn on tranform")
        self.transform_button.setCheckable(True)
        self.transform_button.setChecked(False)
        if xform_path is not None:
            self.transform_button.clicked.connect(self.toggle_transform)
            self.transform_button.click()
            layout.addWidget(self.transform_button)
        # search row
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Search markers:"))
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("type to filter...")
        self.search_box.textChanged.connect(self.update_available_list)
        row.addWidget(self.search_box)
        # Available markers list
        self.available_list = QListWidget()
        self.available_list.itemClicked.connect(self.add_marker_from_item)
        layout.addWidget(self.available_list)
        # Active markers list
        layout.addWidget(QLabel("Active markers:"))
        self.active_list = QListWidget()
        self.active_list.itemClicked.connect(self.remove_marker)
        layout.addWidget(self.active_list)
        row = QHBoxLayout()
        row.addWidget(QLabel("Label points with:"))
        type_as_text_button = QPushButton("Type")
        type_as_text_button.setCheckable(True)
        type_as_text_button.setChecked(False)
        type_as_text_button.clicked.connect(self.toggle_text_type)
        row.addWidget(type_as_text_button)
        seg_as_text_button = QPushButton("Segment")
        seg_as_text_button.setCheckable(True)
        seg_as_text_button.setChecked(False)
        seg_as_text_button.clicked.connect(self.toggle_text_seg)
        row.addWidget(seg_as_text_button)
        layout.addLayout(row)
        # populate available markers
        self.df, self.possible_intersections = self.update_df()
        self.update_available_list()

    def toggle_transform(self):
        if self.transform_button.isChecked():
            self.transform_button.setText("Turn on transform")
        else:
            self.transform_button.setText("Turn off transform")
        self.update_df()

    def update_df(self) -> tuple[pd.DataFrame, set[str]]:
        if self.active_markers:
            df = self.atlas.filter_by_makers(self.active_markers)
        else:
            df = self.atlas.df
        if self.transform_button.isChecked():
            self.points.data = df[["tz", "ty", "tx"]]
        else:
            self.points.data = df[["z", "y", "x"]]
        self.points.features = df[["name", "codes", "type", "seg"]]
        return df, self.atlas.get_markers_expressed_by_any(df.index)

    def update_available_list(self):
        text = self.search_box.text().lower()
        self.available_list.clear()
        for m in sorted(self.possible_intersections)[::-1]:
            if text in m.lower() and m not in self.active_markers:
                self.available_list.addItem(m)

    def add_marker_from_item(self, item: QListWidgetItem):
        marker = item.text()
        self.active_markers.add(marker)
        self.active_list.addItem(marker)
        self.df, self.possible_intersections = self.update_df()
        self.update_available_list()

    def remove_marker(self, item: QListWidgetItem):
        marker = item.text()
        assert marker in self.active_markers
        self.active_markers.remove(marker)
        row = self.active_list.row(item)
        self.active_list.takeItem(row)
        self.df, self.possible_intersections = self.update_df()
        self.update_available_list()

    def toggle_text_type(self):
        if isinstance(self.points.text.string, DirectStringEncoding):
            if self.points.text.string.feature == "type":
                self.points.text = None
                return
            if self.points.text.string.feature == "seg":
                self.points.text = "name"
                return
            if self.points.text.string.feature == "name":
                self.points.text = "seg"
                return
        self.points.text = "type"

    def toggle_text_seg(self):
        if isinstance(self.points.text.string, DirectStringEncoding):
            if self.points.text.string.feature == "type":
                self.points.text = "name"
                return
            if self.points.text.string.feature == "seg":
                self.points.text = None
                return
            if self.points.text.string.feature == "name":
                self.points.text = "type"
                return
        self.points.text = "seg"


class NameCelltypeDialog(QWidget):
    def __init__(self, aw: "AnnotatorWidget"):
        super().__init__(flags=Qt.Popup)
        self.setWindowTitle("Pick Name")
        layout = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("New name"))
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.addItems(aw.labels_order)
        proxy = QSortFilterProxyModel(self.combo)
        proxy.setSourceModel(self.combo.model())
        proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        completer = QCompleter(proxy, self.combo)
        completer.setCompletionMode(QCompleter.PopupCompletion)
        self.combo.setCompleter(completer)
        self.combo.lineEdit().textEdited.connect(proxy.setFilterFixedString)
        row.addWidget(self.combo)
        layout.addLayout(row)
        # Renuame button
        self.rename_button = QPushButton("Change to name")
        layout.addWidget(self.rename_button)
        self.rename_button.clicked.connect(aw.change_name_cb)
        self.setLayout(layout)


class AnnotatorWidget(QWidget):
    def __init__(self, viewer: Viewer, config: Config, marker: str, spec_name: str):
        """
        Start annotating

        viewer: the napari viewer
        config: the configuration file
        marker: the marker to be annotating
        spec_name: the name of the specimen we are annotating
        """
        super().__init__()
        self.config = config
        self.marker = marker
        self.viewer = viewer
        self.c3d = get_n3d_counter(viewer)
        self.spec_name = spec_name
        self.eve_points = next(
            p.layer
            for p in self.c3d.cell_type_gui_and_data
            if p.layer.name.lower() == "eve"
        )
        self.labels_order = config.get_landmark_names()
        self.eve_points.events.data.connect(self.callback)
        for ctgad in self.c3d.cell_type_gui_and_data:
            ctgad.layer.events.data.connect(partial(self.snap_callback, ctgad.layer))
        # GUI stuff
        layout = QVBoxLayout()
        self.setLayout(layout)
        # next_name label
        row = QHBoxLayout()
        self.next_name = QLabel(self.labels_order[0])
        row.addWidget(self.next_name)
        discard = QPushButton("Discard name")
        discard.clicked.connect(self.discard_cb)
        row.addWidget(discard)
        layout.addLayout(row)
        # setup name box
        self.rename_selected = QPushButton("Rename selected")
        self.rename_selected.clicked.connect(self.launch_rename_cb)
        layout.addWidget(self.rename_selected)
        self.align = QPushButton("Align")
        layout.addWidget(self.align)
        self.align.clicked.connect(self.align_cb)
        self.peak_layer = Points(ndim=3)
        self.snap_box = QPushButton("Snap off")
        self.snap_box.setCheckable(True)
        self.snap_box.setChecked(False)
        self.snap_box.clicked.connect(self.setup_snap_cb)
        layout.addWidget(self.snap_box)
        # Image layer dropdown
        row = QHBoxLayout()
        image_label = QLabel("image layer")
        image_label.setToolTip(
            "the image layer containing cells we snap to the center of."
        )
        row.addWidget(image_label)
        self.image_dropdown = QComboBox()
        self.image_dropdown.setToolTip(
            "the image layer containing cells we snap to the center of."
        )
        self.image_dropdown.addItems(
            [l.name for l in self.viewer.layers if isinstance(l, Image)]
        )
        row.addWidget(self.image_dropdown)
        layout.addLayout(row)
        # Sigma input
        row = QHBoxLayout()
        sigma_label = QLabel("sigma")
        sigma_label.setToolTip(
            "the blur applied to the image before finding peaks. Larger numbers gets closer to the center but starts skipping some cells."
        )
        row.addWidget(sigma_label)
        self.sigma_input = QDoubleSpinBox()
        self.sigma_input.setToolTip(
            "the blur applied to the image before finding peaks. Larger numbers gets closer to the center but starts skipping some cells."
        )
        self.sigma_input.setValue(4.0)
        row.addWidget(self.sigma_input)
        layout.addLayout(row)
        self.cell_type_dialog = NameCelltypeDialog(self)

    def callback(self, event: Event | None):
        if event is not None:
            print(event.action)
        if event is None or event.action == "added":
            n_points = len(self.eve_points.data)
            extra_labels = self.labels_order + [""] * n_points
            layer = self.eve_points
            labels = extra_labels[: len(layer.data)]
            layer.text = labels
            self.next_name.setText(extra_labels[len(layer.data)])
            return
        if event.action == "removing":
            # TEST show that n3dcounter undo doesnt shift order
            # show that deleting the first one sends the first value to end
            for index in event.data_indices:
                if index + 1 == len(self.eve_points.data):
                    continue
                print("shifting", self.labels_order)
                value = self.labels_order.pop(index)
                self.labels_order.append(value)
                print("shifted", self.labels_order)
        if event.action in ["removed", "changed"]:
            n_points = len(self.eve_points.data)
            extra_labels = self.labels_order + [""] * n_points
            print(extra_labels[n_points])
            self.next_name.setText(extra_labels[n_points])
            

    def change_name_cb(self):
        new_name = self.cell_type_dialog.combo.currentText()
        selection = self.eve_points.selected_data
        if len(selection) != 1:
            raise ValueError("Exactly one point must be selected")
        (index,) = selection
        old_name = self.labels_order[index]
        old_index = self.labels_order.index(new_name)
        self.labels_order[index] = new_name
        self.labels_order[old_index] = old_name
        self.callback(None)
        self.cell_type_dialog.close()

    def discard_cb(self):
        n_points = len(self.eve_points.data)
        name_to_discard = self.labels_order.pop(n_points)
        self.labels_order.append(name_to_discard)
        self.next_name.setText(self.labels_order[n_points])


    def launch_rename_cb(self):
        self.cell_type_dialog.move(self.mapToGlobal(self.rect().center()))
        self.cell_type_dialog.show()

    def align_cb(self):
        points = self.c3d.save_points_to_df().reset_index(drop=True)
        points["name"] = ""
        points.loc[points["cell_type"] == self.eve_points.name, "name"] = (
            self.eve_points.text.string.array
        )
        marker_dir = self.config.root_dir / self.marker
        marker_dir.mkdir(exist_ok=True)
        points.to_csv(marker_dir / f"{self.spec_name}-moving.csv")
        aligned, error = align(points, self.config, marker_dir, self.spec_name)
        print(error)
        aligned["origin"] = self.spec_name
        aligned.to_csv(marker_dir / f"{self.spec_name}-aligned.csv")


    def setup_snap_cb(self):
        layer = self.viewer.layers[self.image_dropdown.currentText()]
        sigma = self.sigma_input.value()
        peaks_name = f"{layer.name}-peaks{sigma}"
        try:
            self.peak_layer = self.viewer.layers[peaks_name]
        except KeyError:
            blured_data = ndi.gaussian_filter(layer.data, sigma=sigma)
            # all points have scale 1
            peaks = peak_local_max(blured_data, 5) * layer.scale
            self.peak_layer = self.viewer.add_points(
                peaks,
                translate=layer.translate,
                visible=False,
                name=peaks_name,
                out_of_slice_display=True,
            )
        if self.snap_box.isChecked():
            self.snap_box.setText("Snap on")
        else:
            self.snap_box.setText("Snap off")

    def snap(self, points_df: np.ndarray, index=-1):
        point = points_df[index]
        dist = np.linalg.norm(np.abs(self.peak_layer.data - point), axis=1)
        min = dist.min()
        print(min)
        if min < self.eve_points.current_size / 2:
            points_df[index] = self.peak_layer.data[dist == min]
        else:
            print("Point too far, refused to snap")

    def snap_callback(self, layer: Points, event: Event):
        print(layer.name)
        if event.action != "added" or not self.snap_box.isChecked():
            return
        self.snap(layer.data)
        layer.refresh()



class PointsSelectionWidget(QWidget):
    def __init__(
        self,
        unamed_layer: Points,
        named_average: Points,
        cells: pd.DataFrame,
        config: Config,
        marker_name: str,
    ):
        super().__init__()
        self.config = config
        self.unamed_layer = unamed_layer
        self.unamed_index = pd.Index([])
        self.named_average = named_average
        self.cells = cells
        self.old_cells = self.cells[["name", "named"]].copy()
        layout = QVBoxLayout()
        self.setLayout(layout)
        layout.addWidget(QLabel("Name Cells"))
        self.line_edit = QLineEdit()
        layout.addWidget(self.line_edit)
        self.assign = QPushButton("Asign name")
        layout.addWidget(self.assign)
        self.assign.clicked.connect(self.assign_cb)
        self.undo = QPushButton("undo")
        layout.addWidget(self.undo)
        self.undo.clicked.connect(self.undo_cb)
        self.done = QPushButton("Detect Coexpression")
        layout.addWidget(self.done)
        self.done.clicked.connect(self.done_cb)
        self.origin_color_series = cells.groupby("origin").aggregate("first")["color"]
        self.origin_show_hides = {}
        for origin, color in self.origin_color_series.items():
            if color:
                btn = QPushButton(f"Hide {origin} cells")
                layout.addWidget(btn)
                btn.setCheckable(True)
                btn.setChecked(True)
                btn.setStyleSheet(f"background-color: {color};")

                btn.clicked.connect(
                    lambda _checked, o=origin: self.toggle_hide_layer(o)
                )
                self.origin_show_hides[origin] = btn
        self.reset_layers()

    def toggle_hide_layer(self, origin: str):
        "toggles the show hide status of an origin"

        mask = self.cells["origin"] == origin
        self.cells.loc[mask, "hidden"] = ~self.cells.loc[mask, "hidden"]
        btn = self.origin_show_hides[origin]
        if btn.isChecked():
            color = self.origin_color_series.loc[origin]
            btn.setStyleSheet(f"background-color: {color};")
            btn.setText(f"Hide {origin} cells")
        else:
            btn.setStyleSheet("background-color: gray;")
            btn.setText(f"Show {origin} cells")
        self.reset_layers()

    def undo_cb(self):
        self.cells[["name", "named"]] = self.old_cells
        self.reset_layers()

    def assign_cb(self):
        self.old_cells = self.cells[["name", "named"]].copy()
        name = self.line_edit.text()
        if " " in name:
            raise ValueError("Invalid name. No spaces aloud")
        selected_indices = self.unamed_index[list(self.unamed_layer.selected_data)]
        if (
            self.cells.loc[
                self.cells.index.isin(selected_indices) | (self.cells.name == name),
                "origin",
            ]
            .value_counts()
            .max()
            > 1
        ):
            raise ValueError("Only one cell per origin can get this name")
        self.cells.loc[selected_indices, ["name", "named"]] = (name, True)
        self.reset_layers()

    def done_cb(self):
        """
        mark hidden origins as complete
        generate coexpression.csv
        """
        # mark complete
        self.cells.loc[
            self.cells["hidden"] & self.cells["color"].astype(bool), "complete"
        ] = True
        self.cells[["name", "named", "z", "y", "x", "origin", "complete"]].to_csv(
            "grouped.csv"
        )

        # colocalization

    def reset_layers(self):
        unamed_layer_mask = (~self.cells["named"]) & (
            ~self.cells["hidden"]
            & (~self.cells["name"].isin(self.config.get_landmark_names()))
        )
        unamed_df = self.cells.loc[unamed_layer_mask, ["z", "y", "x"]] * 10
        self.unamed_layer.data = unamed_df
        self.unamed_layer.data.setflags(write=False)
        self.unamed_index = unamed_df.index
        self.unamed_layer.face_color = self.cells.loc[
            unamed_layer_mask, "color"
        ].tolist()
        name_df = (
            self.cells.loc[self.cells["named"]].groupby("name")[["z", "y", "x"]].mean()
        )
        self.named_average.data = name_df[["z", "y", "x"]] * 10
        self.named_average.text = list(name_df.index)


def to_cmtk(df: pd.DataFrame):
    strings: list[str] = []
    for _, row in df.iterrows():
        strings.append(f"{row['x']} {row['y']} {row['z']} {row['name']}")
    strings.append("\n")
    return "\n".join(strings)


def align(
    df: pd.DataFrame, config: Config, marker_dir: Path, spec_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    returns aligned as well as error matrix
    """
    # TODO filter type
    atlas = Atlas.create(config)
    landmarks = atlas.df.loc[atlas.df["name"].isin(config.get_landmark_names())]
    template_path = marker_dir / "template.landmarks"
    template_path.write_text(to_cmtk(landmarks))
    moving_path = marker_dir / "moving.landmarks"
    moving_path.write_text(to_cmtk(df))
    out = marker_dir / f"{spec_name}-xform"
    args = (
        "fit_affine_xform_landmarks",
        Path("template.landmarks"),
        moving_path,
        out,
    )
    run(args, cwd=marker_dir, check=True, capture_output=False)
    calc_dst_points = pd.DataFrame(
        (-CMTKtransform(out)).xform(df[["x", "y", "z"]]), columns=["x", "y", "z"]
    )
    calc_dst_points["name"] = np.array(df["name"])
    calc_landmarks = calc_dst_points.loc[df["name"].isin(landmarks["name"])]
    # match on name
    calc_landmarks.index = calc_landmarks["name"]
    landmarks.index = landmarks.name
    error = calc_landmarks[["x", "y", "z"]] - landmarks[["x", "y", "z"]]
    error["norm"] = np.linalg.norm(error[["x", "y", "z"]], axis=1)
    high_error = error.loc[error["norm"] > 10]
    if len(high_error) != 0:
        warn("some cells had high error")
    return calc_dst_points, error


def inverse_transform(xform_path: Path, df: pd.DataFrame) -> pd.DataFrame:
    """
    returns a dataframe with the atlas coord df transformed
    """
    inverse_xform = CMTKtransform(xform_path)
    out = pd.DataFrame(
        inverse_xform.xform(df[["x", "y", "z"]]), columns=["x", "y", "z"]
    )
    out["name"] = df["name"]
    return out


def aggregate(
    dfs: list[pd.DataFrame],
    grouped: pd.DataFrame | None,
    viewer: Viewer,
    color_palette: list[str],
    config: Config,
    marker_name: str,
):
    dfs_to_add = []
    for df in dfs:
        if grouped is None or df["origin"].iloc[0] not in grouped["origin"]:
            df["named"] = False
            df["complete"] = False
            dfs_to_add.append(df)
    if grouped is None:
        df = pd.concat(dfs_to_add)
    else:
        df = pd.concat(
            dfs_to_add
            + [grouped[["name", "named", "z", "y", "x", "origin", "complete"]]]
        )
    df = df.reset_index(drop=True)
    df["hidden"] = False
    umn_mask = df["name"].isin(config.get_landmark_names())
    color_pallete_series = pd.Series(
        "", index=df.groupby("origin")["complete"].first().sort_values().index
    )
    color_palette_size = min(len(color_palette), len(color_pallete_series))
    color_pallete_series.iloc[: color_palette_size] = color_palette[: color_palette_size]
    df["color"] = np.array(color_pallete_series[df["origin"]])
    df["hidden"] = np.array(~color_pallete_series.astype(bool)[df["origin"]])
    landmarks = df.loc[umn_mask]
    unknown_marker = df.loc[~umn_mask]
    points = viewer.add_points(
        unknown_marker[["z", "y", "x"]] * 10.0,
        name="unknown_marker",
        size=50,
        out_of_slice_display=True,
    )
    points.data.setflags(write=False)
    landmark_points = viewer.add_points(
        landmarks[["z", "y", "x"]] * 10.0,
        face_color="white",
        name="eve landmarks",
        size=50,
        out_of_slice_display=True,
    )
    landmark_points.data.setflags(write=False)
    named_average = viewer.add_points(
        ndim=3,
        symbol="star",
        name="average position",
        out_of_slice_display=True,
        size=50,
    )
    dw = viewer.window.add_dock_widget(
        PointsSelectionWidget(points, named_average, df, config, marker_name)
    )
    return dw.widget()


def load_imaris(path: Path):
    from n3d_counter_postproc import read_into_napari
    viewer = read_into_napari(path, load_labels=True)
    
# atlas = Atlas.create()
# bar_df = atlas.filter_by_makers(["BAR"])
# test_df = pd.concat([bar_df, atlas.df.loc[atlas.df["name"].isin(config.get_landmark_names())]])
# eg_dfs: list[pd.DataFrame] = []
# for i in range(10):
# eg_df = test_df.copy()
# eg_df[["z", "y", "x"]] += np.random.default_rng().normal(size=(len(test_df), 3)) / 2
# eg_df["origin"] = f"origin {i}"
# print(eg_df.iloc[0])
# eg_dfs.append(eg_df)
# dfs = eg_dfs
# import napari

# viewer = napari.Viewer()
# self = find_neighbors(eg_dfs, None, viewer, ["green", "red"], "test")

def launch():
    viewer = napari.current_viewer()
    assert viewer is not None
    launcher = ENeuroLauncher(viewer)
    viewer.window.add_dock_widget(viewer)
