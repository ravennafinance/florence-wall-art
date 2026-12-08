"""First slice: build one test tile around the Ponte Vecchio.

Usage:
    python build_test_tile.py data/raw/florence_band.osm

Writes to out/test_tile/:
    test_tile.3mf     one object per colour role, ready for Bambu Studio
    test_tile.glb     same geometry for Blender (see blender/setup_scene.py)
    insert_*.stl      landmark inserts, to print separately (D8)
    preview.png       top-down preview with grazing light
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from florence import config, model, oblique, preview
from florence.osm import Projector, load_osm

BONE = np.array([0.93, 0.91, 0.86])
RIVER = np.array([0.72, 0.78, 0.78])
GREEN = np.array([0.78, 0.81, 0.72])


def main(osm_path: str):
    cfg = config.load("project")
    landmarks = config.load("landmarks")["landmark"]
    p, t = cfg["panel"], cfg["test_tile"]
    proj = Projector(p["crs"], t["center_lon"], t["center_lat"], p["scale"])
    data = load_osm(osm_path, proj)
    counts = {k: len(data.of(k)) for k in ("building", "highway", "water", "waterway", "green", "bridge", "wall")}
    print("features:", counts)

    square = model.tile_square((0, 0), t["size_mm"])
    parts = model.build_tile(data, square, cfg, landmarks, proj)
    out = Path("out/test_tile"); out.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    for name, mesh in parts.items():
        if name.startswith("insert_"):
            mesh.export(out / f"{name}.stl")
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(out / "test_tile.3mf")
    glb = scene.copy(); glb.apply_scale(0.001)  # glTF in metres for Blender
    glb.export(out / "test_tile.glb")
    for name, mesh in parts.items():
        print(f"  {name:28s} {len(mesh.faces):8d} faces  top {mesh.bounds[1][2]:.1f} mm")

    lv = model.levels(cfg)
    ppm = 4.0
    hm = preview.heightmap(model.HEIGHTS, square.bounds, ppm)
    sh = preview.shade(hm, ppm)
    col = np.where((hm <= lv.river_top + 0.01)[..., None], RIVER, BONE)
    col = np.where((np.abs(hm - lv.green_top) < 0.01)[..., None], GREEN, col)
    flat = np.sin(np.radians(25))  # brightness of flat ground
    img = np.clip(col * (0.25 + 0.75 * sh[..., None] / flat), 0, 1)
    plt.imsave(out / "preview.png", img)
    oblique.render(hm, ppm, str(out / "preview_oblique.png"), river_top=lv.river_top)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
