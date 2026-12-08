"""Build the whole panel (D2): every tile, plus an overview preview.

Usage:
    python build_panel.py data/raw/florence_band.osm [--no-landmarks]

Writes to out/panel/:
    tiles/tile_r{row}_c{col}.3mf   one per tile, one object with a part per colour role
    overview.png                   the whole panel with grazing light
    tiles.png                      tile outlines over the overview
    report.txt                     tile sizes, plate fit, volumes
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from shapely.geometry import box

from florence import config, fill, landmarks as lmk, model, preview, threemf
from florence.osm import Projector, load_osm

BONE = np.array([0.93, 0.91, 0.86])
RIVER = np.array([0.72, 0.78, 0.78])
GREEN = np.array([0.78, 0.81, 0.72])


def main(osm_path: str, skip_landmarks: bool):
    cfg = config.load("project")
    landmarks = config.load("landmarks")["landmark"]
    p, tc = cfg["panel"], cfg["tiles"]
    proj = Projector(p["crs"], p["center_lon"], p["center_lat"], p["scale"])
    data = load_osm(osm_path, proj)
    W, H = p["width_mm"], p["height_mm"]
    panel = box(-W / 2, -H / 2, W / 2, H / 2)
    # leave room for buildings that cross a seam to stay whole (D11)
    target = tc["max_size_mm"] - 2 * tc["seam_slack_mm"]
    ncol = int(np.ceil(W / target))
    nrow = int(np.ceil(H / target))
    tw, th = W / ncol, H / nrow
    slack_x = (tc["max_size_mm"] - tw) / 2
    slack_y = (tc["max_size_mm"] - th) / 2
    for f in data.of("building"):
        if f.tags.get("name") in cfg["history"]["as_houses"]:
            f.tags = {"building": "yes", "generated": "post_1490"}
    # landmarks become inserts (D8): tag their footprints so tiles leave a socket
    lm_feats = {}
    if not skip_landmarks:
        for lm in landmarks:
            if lm.get("model") == "bridge":
                continue
            feats = [f for f in data.of("building") if f.geom.intersects(panel) and (
                     f.tags.get("name") in lm.get("match_name", [])
                     or f.tags.get("wikidata") in lm.get("match_wikidata", []))]
            for f in feats:
                f.tags["landmark"] = lm["key"]
            if feats:
                lm_feats[lm["key"]] = (lm, feats)
        print("landmarks:", ", ".join(lm_feats) or "none", flush=True)
    extra = fill.compute(data, panel, cfg)
    data.features += extra
    trees = fill.trees(data, [], panel, cfg)
    print(f"filled: {sum(e.kind == 'building' for e in extra)} house areas, "
          f"{sum(e.kind == 'green' for e in extra)} gardens, {len(trees)} trees", flush=True)
    squares = {}
    for r in range(nrow):
        for c in range(ncol):
            x0 = -W / 2 + c * tw
            y0 = H / 2 - (r + 1) * th  # row 0 at the top (north)
            squares[(r, c)] = box(x0, y0, x0 + tw, y0 + th)

    # each building belongs to the tile holding its centroid (D11: seams run around buildings)
    owner = {}
    for f in data.of("building"):
        if not f.geom.intersects(panel) or f.tags.get("landmark"):
            continue
        c = f.geom.centroid
        col = int(np.clip((c.x + W / 2) // tw, 0, ncol - 1))
        row = int(np.clip((H / 2 - c.y) // th, 0, nrow - 1))
        # whole building only if it doesn't stick out too far; otherwise it is cut at the seam,
        # which the house split turns into a party wall between two houses
        sq = squares[(row, col)]
        bx0, by0, bx1, by1 = f.geom.bounds
        sx0, sy0, sx1, sy1 = sq.bounds
        if (sx0 - bx0) <= slack_x and (bx1 - sx1) <= slack_x and (sy0 - by0) <= slack_y and (by1 - sy1) <= slack_y:
            owner[f.osm_id] = (row, col)

    out = Path("out/panel"); (out / "tiles").mkdir(parents=True, exist_ok=True)
    heights, report = [], []
    plate = 256.0
    print(f'{nrow} x {ncol} tiles of {tw:.0f} x {th:.0f} mm', flush=True)
    t0 = time.time()
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--tiles=")), None)
    for (r, c), sq in squares.items():
        if only and f"r{r}c{c}" not in only:
            continue
        parts = model.build_tile(data, sq, cfg, landmarks, proj, owner=owner, tile_id=(r, c),
                                 panel=panel, skip_landmarks=skip_landmarks, trees=trees)
        heights += list(model.HEIGHTS)
        placed = {}
        for name, mesh in parts.items():
            m = mesh.copy()
            m.apply_translation((-sq.centroid.x, -sq.centroid.y, 0))  # centre on the plate
            placed[name] = m
        # one object, one part per colour role (no slicer overlap / floating warnings)
        threemf.write(out / "tiles" / f"tile_r{r}_c{c}.3mf", placed, f"tile_r{r}_c{c}")
        mn = np.min([m.bounds[0] for m in placed.values()], axis=0)
        mx = np.max([m.bounds[1] for m in placed.values()], axis=0)
        size = mx - mn
        vol = sum(m.volume for m in parts.values()) / 1000
        fits = size[0] <= plate and size[1] <= plate
        report.append(f"r{r} c{c}: {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm, "
                      f"{vol:.0f} cm3 solid{'' if fits else '  DOES NOT FIT PLATE'}")
        print(report[-1], f"({time.time() - t0:.0f}s)", flush=True)

    # build each landmark insert once, for the whole panel
    (out / "inserts").mkdir(exist_ok=True)
    for key, (lm, feats) in lm_feats.items():
        model.HEIGHTS.clear()
        model.ROLE[0] = "landmark"
        from shapely.ops import unary_union
        fp = unary_union([f.geom for f in feats]).intersection(panel)
        mesh = lmk.build(key, lm, fp, cfg)
        if mesh is None:
            continue
        # the insert stands in a socket on the (possibly raised) slope
        c0 = fp.representative_point()
        dz = model.lift_at(model.slope_bands(cfg, proj, fp), c0.x, c0.y)
        heights += [(g, z + dz, r) for g, z, r in model.HEIGHTS]
        m = mesh.copy()
        c = fp.centroid
        m.apply_translation((-c.x, -c.y, -m.bounds[0][2]))
        m.export(out / "inserts" / f"{key}.stl")
        ext = m.bounds[1] - m.bounds[0]
        report.append(f"insert {key}: {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, {m.volume / 1000:.0f} cm3 solid")
        print(report[-1], flush=True)

    lv = model.levels(cfg)
    ppm = 1.5
    hm = preview.heightmap(heights, panel.bounds, ppm)
    sh = preview.shade(hm, ppm)
    col = np.where((hm <= lv.river_top + 0.01)[..., None], RIVER, BONE)
    col = np.where((np.abs(hm - lv.green_top) < 0.01)[..., None], GREEN, col)
    flat = np.sin(np.radians(25))
    img = np.clip(col * (0.25 + 0.75 * sh[..., None] / flat), 0, 1)
    plt.imsave(out / "overview.png", img)
    export_viewer(heights, panel, out / "viewer")

    fig, ax = plt.subplots(figsize=(25, 10), dpi=100)
    ax.imshow(img, extent=(-W / 2, W / 2, -H / 2, H / 2))
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--tiles=")), None)
    for (r, c), sq in squares.items():
        if only and f"r{r}c{c}" not in only:
            continue
        x, y = sq.exterior.xy
        ax.plot(x, y, color="#c0392b", lw=0.6, alpha=0.6)
        ax.text(sq.centroid.x, sq.centroid.y, f"r{r}c{c}", color="#c0392b", fontsize=8, ha="center", alpha=0.7)
    ax.set_axis_off(); plt.tight_layout(); fig.savefig(out / "tiles.png"); plt.close(fig)

    total = sum(float(l.split(",")[1].split()[0]) for l in report if l.startswith("r"))
    report.append(f"total solid volume {total / 1000:.1f} litres (about {total * 1.24 / 1000:.1f} kg PLA if 100% solid)")
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(report[-1])


def export_viewer(heights, panel, vdir: Path, ppm: float = 2.0):
    """Height and role maps for the web viewer: height in 1/100 mm packed in R (high) and G (low)."""
    from PIL import Image
    vdir.mkdir(parents=True, exist_ok=True)
    hm, rm = preview.heightmap(heights, panel.bounds, ppm, with_roles=True)
    q = np.clip(np.round(hm * 100), 0, 65535).astype(np.uint16)
    rgb = np.zeros(q.shape + (3,), np.uint8)
    rgb[..., 0] = q >> 8
    rgb[..., 1] = q & 255
    rgb[..., 2] = rm * 50  # role code, spaced out so it survives any filtering
    Image.fromarray(rgb, "RGB").save(vdir / "panel_maps.png", optimize=True)
    (vdir / "panel_meta.json").write_text(
        '{"width_mm": %g, "height_mm": %g, "px_per_mm": %g, "max_h": %g}' % (
            panel.bounds[2] - panel.bounds[0], panel.bounds[3] - panel.bounds[1], ppm, float(hm.max())))


if __name__ == "__main__":
    main(sys.argv[1], "--no-landmarks" in sys.argv)
