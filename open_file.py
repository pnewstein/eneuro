from pathlib import Path

from napari_3d_counter import Count3D, CellTypeConfig
import napari_scripts as ns
import pandas as pd
from skimage.feature import blob_log
from pneuro import AnnotatorWidget, Config, ENeuroLauncher

viewer = ns.get_viewer_from_file(Path('/Volumes/DoeLab65TB/lab_member_data/Peter Newstein/data/20261014-stain_nkx6_gfp/rotated/S1.ome.tiff'), 0)

nkx6_chan = viewer.layers[-1]
scale = nkx6_chan.scale
log = blob_log(nkx6_chan.data, min_sigma=.75/scale, max_sigma=1.2/scale, num_sigma=5, threshold=0.02)

def line_lengths(data, scale=None):
    s = np.ones(np.asarray(data[0]).shape[1]) if scale is None else np.asarray(scale)
    return [float(np.linalg.norm((np.asarray(p[1]) - np.asarray(p[0])) * s)) for p in data]


quant_dir = Path().home() / "bh1_on_nkx6"
quant_dir.mkdir(parents=True, exist_ok=True)
rand_key_path = quant_dir / "rand_key.json"


# ns.generate_random_key(
# rand_key_path,
# list(
# Path('/Volumes/DoeLab65TB/lab_member_data/Peter Newstein/data/20260225-stain_c155_bh1/rotated').glob("*.tiff"),
# ),
# )


i = 5
df = pd.read_csv(f"{rand_key_path}_{i}.csv")
viewer = ns.get_random_viewer(rand_key_path, i)
count_3d = Count3D(
    viewer,
    [
        CellTypeConfig("Eve", outline_size=20, out_of_slice_point_size=5),
        CellTypeConfig("Test", outline_size=20, out_of_slice_point_size=5),
        CellTypeConfig("Nkx6", outline_size=20, out_of_slice_point_size=5),
    ],
)
count_3d.read_points_from_df(df)
viewer.window.add_dock_widget(count_3d)
config = config.get_default()

## Read sen-lin files
viewer = ns.get_viewer_from_file(
    Path(
        "/Volumes/DoeLab65TB/lab_member_data/Sen-Lin Lai/Images/Zeiss/Motor neurons/Nkx6/HGTX-GFP.FPTB_BDSC#96793 405pMad 488GFP 555Eve 647Hb9 S16 01.czi"
    ),
    0,
)
count_3d = Count3D(
    viewer,
    [
        CellTypeConfig("Eve", outline_size=20, out_of_slice_point_size=5),
        CellTypeConfig("THb9", outline_size=20, out_of_slice_point_size=5),
        CellTypeConfig("Nkx6", outline_size=20, out_of_slice_point_size=5),
    ],
)
viewer.window.add_dock_widget(count_3d)
ns.bind_key(viewer, ["p__", "__p", "g_m"])
ns.bind_key(viewer, ["p___", "_p__", "gm__"])
self = AnnotatorWidget(viewer, config, "THB9", "a1")
viewer.window.add_dock_widget(self)

df = df.rename({"column_1": "name", "column_2": "x", "column_3": "y", "column_4": "z"})
viewer.add_points(df.select(list("zyx")))
# get counts of els
atlas.df[atlas.df["type"].str.contains("ELC")]["seg"].value_counts()
points.to_csv("eg1_points.csv")
av = AtlasViewer(
    self.viewer,
    config,
    config.root_dir / f"{self.marker}/{self.spec_name}-xform",
)
Path('/Users/petern/.local/share/eneuro-atlas/THB9/a10-xform')

av = AtlasViewer(
    self.viewer,
    config,
    config.root_dir / f"{self.marker}/{self.spec_name}-xform",
)

Path('/Users/petern/.local/share/eneuro-atlas/THB9/a1-xform')
