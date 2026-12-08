"""Turn OSM features into printable meshes for one tile.

Objects per tile (one per colour role, so the AMS can colour per object, D4):
  ground     street and piazza level slab
  river      recessed Arno surface (D10)
  green      gardens and countryside, slightly raised
  buildings  generated houses and palazzi with courtyards (D1, D10)
  insert_*   landmarks, exported separately for printing in their own orientation (D8)
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from .osm import OsmData, polygons
from . import houses


@dataclass
class Levels:
    river_top: float
    ground_top: float
    green_top: float


def levels(cfg: dict) -> Levels:
    b = cfg["base"]
    river_top = b["river_floor_mm"]
    ground_top = max(b["thickness_mm"], river_top + b["river_depth_mm"])
    return Levels(river_top, ground_top, ground_top + 0.4)


def _rand(osm_id: str, seed: int) -> float:
    h = hashlib.sha1(f"{seed}:{osm_id}".encode()).digest()
    return int.from_bytes(h[:4], "big") / 2**32


def _fill_small_holes(poly: Polygon, min_area: float) -> Polygon:
    keep = [r for r in poly.interiors if Polygon(r).area >= min_area]
    return Polygon(poly.exterior, keep)


HEIGHTS: list = []  # (polygon, top z, role) triples, used for previews and the web viewer
ROLE = ["ground"]   # role of the geometry being extruded right now


def extrude(geom, z0: float, z1: float) -> list[trimesh.Trimesh]:
    out = []
    if z1 - z0 <= 0.01:
        return out
    for p in polygons(geom):
        p = p.buffer(0)
        if p.area < 0.05:
            continue
        for q in polygons(p):
            m = trimesh.creation.extrude_polygon(q, z1 - z0)
            m.apply_translation((0, 0, z0))
            out.append(m)
            HEIGHTS.append((q, z1, ROLE[0]))
    return out


def compress_height(h: float, start: float, cap: float) -> float:
    """Leave heights below `start` alone, then ease toward `cap` (D5)."""
    if h <= start or cap <= start:
        return min(h, cap) if cap > 0 else h
    span = cap - start
    return start + span * (1 - math.exp(-(h - start) / span))


def building_height_mm(f, cfg: dict) -> float:
    bc = cfg["buildings"]
    k = 1000.0 / cfg["panel"]["scale"]
    t = f.tags
    h = None
    try:
        if "height" in t:
            h = float(t["height"].split()[0])
        elif "building:levels" in t:
            floors = min(float(t["building:levels"]), bc.get("max_floors_1490", 99))
            h = floors * bc["floor_height_m"]
    except ValueError:
        h = None
    if h is None:
        r = _rand(f.osm_id, bc["seed"])
        floors = bc["default_floors_min"] + round(r * (bc["default_floors_max"] - bc["default_floors_min"]))
        if f.geom.area / (k * k) > bc["palazzo_area_m2"]:
            floors = max(floors, bc["palazzo_floors"])
        h = floors * bc["floor_height_m"]
    return h * k * bc.get("vertical_scale", 1.0)


def building_mesh(poly: Polygon, base_z: float, wall_h: float, cfg: dict) -> list[trimesh.Trimesh]:
    bc = cfg["buildings"]
    k = 1000.0 / cfg["panel"]["scale"]
    meshes = extrude(poly, base_z, base_z + wall_h)
    z = base_z + wall_h
    for i in range(1, bc["roof_steps"] + 1):
        inner = poly.buffer(-bc["roof_step_inset_m"] * k * i, join_style=2)
        if inner.is_empty or inner.area < 1.0:
            break
        meshes += extrude(inner, z, z + bc["roof_step_height_m"] * k)
        z += bc["roof_step_height_m"] * k
    return meshes


def house_meshes(f, poly: Polygon, base_z: float, wall_h: float, cfg: dict,
                 ground_z: float | None = None) -> list[trimesh.Trimesh]:
    """Split a block into houses, vary their heights, and give each a pitched roof.
    Adds tower houses, altane (roof loggias) and whole palazzi around a courtyard.
    Walls start at base_z; heights count from ground_z (street level)."""
    lift = 0.0 if ground_z is None else ground_z - base_z
    k = 1000.0 / cfg["panel"]["scale"]
    hc, vc = cfg["houses"], cfg["variety"]
    seed = cfg["buildings"]["seed"]
    block_rng = houses.rng_for(f"{f.osm_id}:block", seed)
    pitch = hc["roof_pitch_deg"] + block_rng.uniform(-1, 1) * vc["pitch_jitter_deg"]
    big_court = any(Polygon(r).area >= 100 * k * k for r in poly.interiors)
    palazzo = (big_court and poly.area <= vc["palazzo_max_m2"] * k * k and "generated" not in f.tags)
    named = bool(f.tags.get("name")) and hc.get("keep_whole_if_named", True)
    if palazzo or named:
        plots = [(poly, poly, 1.0)]
        if palazzo and not named and "building:levels" not in f.tags:
            wall_h = cfg["buildings"]["palazzo_floors"] * vc["palazzo_floor_height_m"] * k * cfg["buildings"].get("vertical_scale", 1.0) + lift
    else:
        plots = houses.split_block(poly, k, cfg, f.osm_id)
    floor = cfg["buildings"]["floor_height_m"] * k
    out = []
    for i, (plot, band, factor) in enumerate(plots):
        rng = houses.rng_for(f"{f.osm_id}:{i}", seed)
        jitter = rng.integers(-hc["height_jitter_floors"], hc["height_jitter_floors"] + 1) * floor
        h = max(2 * floor + lift, (wall_h - lift) * factor + lift + jitter)
        roll = rng.random()
        if len(plots) > 1 and plot.area < 120 * k * k and roll < vc["tower_share"]:
            lo, hi = vc["tower_height_m"]
            h = rng.uniform(lo, hi) * k + lift
            out += extrude(plot, base_z, base_z + h)
            for layer, z0, z1 in houses.roof_layers(plot, plot, base_z + h, cfg, k, pitch=18):
                out += extrude(layer, z0, z1)
            continue
        out += extrude(plot, base_z, base_z + h)
        top = base_z + h
        for layer, z0, z1 in houses.roof_layers(plot, band, base_z + h, cfg, k, pitch=pitch):
            out += extrude(layer, z0, z1)
            top = z1
        if roll > 1 - vc["altana_share"] and plot.area > 45 * k * k:
            c = plot.representative_point()
            s2 = 1.8 * k
            alt = box(c.x - s2, c.y - s2, c.x + s2, c.y + s2).intersection(plot)
            if not alt.is_empty:
                out += extrude(alt, base_z + h, max(top, base_z + h) + 2.2 * k)
    return out


def tree_meshes(trees, tile_poly, z0: float) -> list[trimesh.Trimesh]:
    out = []
    for x, y, r, hgt in trees:
        if not tile_poly.contains(Point(x, y)):
            continue
        m = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
        m.apply_scale((r, r, hgt))
        m.apply_translation((x, y, z0 + hgt * 0.55))
        out.append(m)
        HEIGHTS.append((Point(x, y).buffer(r * 0.8, 6), z0 + hgt * 1.4, "green"))
    return out


def match_landmark(f, landmarks: list[dict], proj=None, water=None) -> dict | None:
    """Match by OSM name, or by a point and radius (optionally only buildings over water)."""
    name = f.tags.get("name", "")
    for lm in landmarks:
        if name and name in lm.get("match_name", []):
            return lm
        if f.tags.get("wikidata") and f.tags["wikidata"] in lm.get("match_wikidata", []):
            return lm
        if proj is not None and "match_point" in lm:
            px, py = proj(*lm["match_point"])
            r = lm.get("match_radius_m", 50) * proj.k
            c = f.geom.centroid
            if (c.x - px) ** 2 + (c.y - py) ** 2 <= r * r:
                if not lm.get("over_water") or (water is not None and water.contains(c)):
                    return lm
    return None


def slope_bands(cfg: dict, proj, area: Polygon) -> list[tuple[Polygon, float]]:
    """Modelled hill (D10, "flat with Boboli slope"): concentric terraces around a summit,
    like stacked card in an architect's model. Returns (region, lift_mm) pairs covering `area`."""
    sc = cfg.get("terrain", {}).get("slope", {})
    if not sc.get("enabled") or proj is None or area.is_empty:
        return [(area, 0.0)]
    k = proj.k
    sx, sy = proj(*sc["summit"])
    top, step = sc["top_mm"], sc["step_mm"]
    r_in, r_out = sc["inner_m"] * k, sc["outer_m"] * k
    n = max(1, int(round(top / step)))
    bands, inner = [], None
    for i in range(n, 0, -1):  # i = number of steps up, top first
        r = r_in + (r_out - r_in) * (n - i) / n
        disc = Point(sx, sy).buffer(r, 128)
        ring = disc if inner is None else disc.difference(inner)
        part = ring.intersection(area)
        if not part.is_empty:
            bands.append((part, i * step))
        inner = disc
    rest = area.difference(inner)
    if not rest.is_empty:
        bands.append((rest, 0.0))
    return bands


def lift_at(bands, x: float, y: float) -> float:
    pt = Point(x, y)
    for poly, z in bands:
        if z and poly.intersects(pt):
            return z
    return 0.0


def build_tile(data: OsmData, tile_square: Polygon, cfg: dict, landmarks: list[dict], proj=None,
               owner: dict | None = None, tile_id=None, panel: Polygon | None = None,
               skip_landmarks: bool = False, trees=None) -> dict[str, trimesh.Trimesh]:
    HEIGHTS.clear()
    lv = levels(cfg)
    bc = cfg["buildings"]
    k = 1000.0 / cfg["panel"]["scale"]
    min_court = bc["min_courtyard_m2"] * k * k

    # Water: OSM riverbank areas, with a buffered centre line as fallback.
    water = unary_union([f.geom for f in data.of("water")])
    if water.is_empty:
        water = unary_union([f.geom.buffer(45 * k) for f in data.of("waterway")])

    # Seams along streets (D11): a building belongs to the tile holding its centroid,
    # and the tile edge bends around buildings so it runs through streets and courtyards.
    margin = cfg["tiles"].get("seam_margin_mm", 12)
    core = tile_square.buffer(-margin, join_style=2)
    owned, foreign = [], []
    for f in data.of("building"):
        if not f.geom.intersects(tile_square.buffer(margin)):
            continue
        (owned if core.contains(f.geom.centroid) else foreign).append(f)
    if owner is not None:
        # Whole panel: owner(f) says which tile each building belongs to.
        mine = [f for f in data.of("building") if owner.get(f.osm_id) == tile_id]
        others = [f for f in data.of("building")
                  if owner.get(f.osm_id) not in (None, tile_id) and f.geom.intersects(tile_square)]
        tile_poly = unary_union([tile_square] + [f.geom for f in mine]).difference(
            unary_union([f.geom for f in others]))
        if panel is not None:
            tile_poly = tile_poly.intersection(panel)
        cut = [f for f in data.of("building") if f.osm_id not in owner and not f.tags.get("landmark")
               and f.geom.intersects(tile_square)]
        owned = mine + cut
    elif cfg["tiles"]["seam_mode"] == "streets":
        tile_poly = unary_union([core] + [f.geom for f in owned]).difference(
            unary_union([f.geom for f in foreign])).intersection(tile_square)
    else:
        tile_poly = tile_square
        owned = owned + foreign

    # sockets for landmark inserts (D8): a shallow recess the insert's plug drops into
    from .landmarks import CLEARANCE_MM, PLUG_MM
    import shapely
    tile_poly = shapely.set_precision(shapely.make_valid(tile_poly), 0.001)
    sockets = unary_union([f.geom.buffer(CLEARANCE_MM, join_style=2) for f in data.of("building")
                           if f.tags.get("landmark") and f.geom.intersects(tile_poly)])
    sockets = shapely.intersection(shapely.make_valid(sockets), tile_poly, grid_size=0.001)
    tile_water = water.intersection(tile_poly)
    land = tile_poly.difference(water)
    green = unary_union([f.geom for f in data.of("green")]).intersection(land)
    bridge_decks = [f.geom for f in data.of("bridge")]
    for f in data.of("highway"):
        if f.tags.get("bridge") in ("yes", "viaduct") and f.geom.intersects(water):
            try:
                width = float(f.tags.get("width", "12").split()[0])
            except ValueError:
                width = 12.0
            bridge_decks.append(f.geom.buffer(width * k / 2, cap_style=2))
    bridges = unary_union(bridge_decks).intersection(tile_poly)

    parts: dict[str, list] = {"ground": [], "river": [], "green": [], "buildings": []}
    # snap everything to one 1 µm grid: keeps GEOS overlays robust on near-coincident edges
    def snap(g):
        g = shapely.set_precision(shapely.make_valid(g), 0.001)
        return unary_union(polygons(g)) if g.geom_type == "GeometryCollection" else g
    land, green, tile_water, bridges, sockets = map(snap, (land, green, tile_water, bridges, sockets))
    bands = [(snap(b), dz) for b, dz in slope_bands(cfg, proj, land)]
    I = lambda a, b: shapely.intersection(a, b, grid_size=0.001)
    D = lambda a, b: shapely.difference(a, b, grid_size=0.001)
    for band, dz in bands:
        ROLE[0] = "ground"
        parts["ground"] += extrude(D(D(band, green), sockets), 0, lv.ground_top + dz)
        parts["ground"] += extrude(I(sockets, band), 0, lv.ground_top - PLUG_MM + dz)
        ROLE[0] = "green"
        g = I(green, band)
        parts["green"] += extrude(g, 0, lv.green_top + dz)
        if trees:
            parts["green"] += tree_meshes(trees, g, lv.green_top - 0.3 + dz)
    ROLE[0] = "ground"
    parts["ground"] += extrude(I(bridges, tile_water), 0, lv.ground_top)
    ROLE[0] = "river"
    parts["river"] += extrude(D(tile_water, bridges), 0, lv.river_top)

    lmc = cfg["landmarks"]
    ROLE[0] = "buildings"
    for f in owned:
        if f.tags.get("landmark"):
            continue
        lm = None if skip_landmarks else match_landmark(f, landmarks, proj, water)
        geom = f.geom.intersection(tile_poly)
        # Every building stands on the build plate (z=0); the ground is cut around it below.
        # So no object floats on another and no two objects overlap (slicer warnings).
        base_z = 0.0
        c = f.geom.representative_point()
        street = lv.ground_top + lift_at(bands, c.x, c.y)
        for p in polygons(geom):
            p = _fill_small_holes(p, min_court)
            if lm is not None:
                h = lm.get("height_m", 0) * k or building_height_mm(f, cfg)
                h = compress_height(h, lmc["compress_above_mm"], lmc["height_cap_mm"])
                h += street - base_z
                ROLE[0] = "landmark"
                parts.setdefault(f"insert_{lm['key']}", []).extend(building_mesh(p, base_z, h, cfg))
                continue
            ROLE[0] = "buildings"
            h = compress_height(building_height_mm(f, cfg), lmc["compress_above_mm"], lmc["height_cap_mm"])
            parts["buildings"] += house_meshes(f, p, base_z, h + street - base_z, cfg, street)

    out = {name: solid_union(ms) for name, ms in parts.items() if ms}
    cutters = [m for n, m in out.items() if n == "buildings" or n.startswith("insert_")]
    if cutters:
        cut = _manifold(trimesh.util.concatenate(cutters))
        for n in ("ground", "river", "green"):
            if n in out:
                out[n] = _to_trimesh(_manifold(out[n]) - cut)
    return {n: m for n, m in out.items() if len(m.faces)}


def _manifold(m: trimesh.Trimesh):
    import manifold3d as mf
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, dtype=np.float32),
                               tri_verts=np.asarray(m.faces, dtype=np.uint32)))


def _to_trimesh(mm) -> trimesh.Trimesh:
    u = mm.to_mesh()
    return trimesh.Trimesh(vertices=u.vert_properties[:, :3], faces=u.tri_verts, process=False)


def solid_union(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Merge overlapping solids into one watertight body so slicers don't complain."""
    import manifold3d as mf
    ms = []
    for m in meshes:
        mm = mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, dtype=np.float32),
                                 tri_verts=np.asarray(m.faces, dtype=np.uint32)))
        if not mm.is_empty():
            ms.append(mm)
    if not ms:
        return trimesh.util.concatenate(meshes)
    u = mf.Manifold.batch_boolean(ms, mf.OpType.Add).to_mesh()
    return trimesh.Trimesh(vertices=u.vert_properties[:, :3], faces=u.tri_verts, process=False)


def tile_square(center_xy: tuple[float, float], size: float) -> Polygon:
    cx, cy = center_xy
    s = size / 2
    return box(cx - s, cy - s, cx + s, cy + s)
