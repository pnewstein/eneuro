from pathlib import Path

from napari_3d_counter import Count3D, CellTypeConfig
import napari_scripts as ns
import pandas as pd
from pneuro import AnnotatorWidget, Config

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
config = Config.get_default()
self = AnnotatorWidget(viewer, config, "Nkx6", "a10")
viewer.window.add_dock_widget(self)
