"""Small test print: a square piece of the panel with the same fills, trees and houses.

Usage:
    python build_test_piece.py data/raw/florence_band.osm LON LAT SIZE_MM NAME
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import trimesh
from shapely.geometry import box

from florence import config, fill, model, threemf
from florence.osm import Projector, load_osm


def main(osm, lon, lat, size, name):
    cfg = config.load("project")
    p = cfg["panel"]
    proj = Projector(p["crs"], lon, lat, p["scale"])
    data = load_osm(osm, proj)
    for f in data.of("building"):
        if f.tags.get("name") in cfg["history"]["as_houses"]:
            f.tags = {"building": "yes", "generated": "post_1490"}
    sq = box(-size / 2, -size / 2, size / 2, size / 2)
    extra = fill.compute(data, sq, cfg)
    data.features += extra
    trees = fill.trees(data, [], sq, cfg)
    cfg["tiles"]["seam_mode"] = "grid"  # a test piece is cut straight
    parts = model.build_tile(data, sq, cfg, [], proj, trees=trees, skip_landmarks=True)
    out = Path("out/test_piece"); out.mkdir(parents=True, exist_ok=True)
    for n, m in parts.items():
        print(n, len(m.faces), m.is_watertight)
    threemf.write(out / f"{name}.3mf", parts, name)
    print("closed per part", threemf.check(out / f"{name}.3mf"))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), float(a[3]), float(a[4]), a[5])
