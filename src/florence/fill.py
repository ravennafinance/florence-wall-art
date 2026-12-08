"""Fill open space the way it was in 1490 (D7).

- Squares listed in config [fill].house_squares (Piazza della Repubblica) become dense houses again:
  in 1490 this was the old market quarter. A small market square stays open in the middle.
- The wide 19th-century quays along the Arno are filled with houses, leaving a narrow path at the water.
- Other large gaps between roads become houses or gardens (convent gardens and orti), at random.
- Gardens get small tree tufts (D10).

Everything is computed once for the whole panel, so tiles agree with each other.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from .houses import rng_for
from .osm import Feature, polygons

ROAD_WIDTH_M = {"motorway": 14, "trunk": 12, "primary": 10, "secondary": 9, "tertiary": 8,
                "residential": 6, "unclassified": 6, "living_street": 5, "pedestrian": 5, "service": 4,
                "footway": 2.5, "path": 2, "steps": 2.5, "cycleway": 2, "track": 3}


def roads_area(data, k: float, skip_quays=None):
    parts = []
    for f in data.of("highway"):
        if f.tags.get("bridge") or f.tags.get("tunnel") or f.tags.get("area") == "yes":
            continue
        w = ROAD_WIDTH_M.get(f.tags.get("highway"), 0)
        if not w:
            continue
        g = f.geom
        if skip_quays is not None:
            g = g.difference(skip_quays)  # quays that will be built over (1490) don't count as roads
            if g.is_empty:
                continue
        parts.append(g.buffer(w * k / 2, cap_style=2, join_style=2))
    return unary_union(parts)


def compute(data, panel: Polygon, cfg: dict) -> list[Feature]:
    fc = cfg["fill"]
    k = 1000.0 / cfg["panel"]["scale"]
    seed = cfg["buildings"]["seed"]
    work = panel.buffer(40 * k)
    water = unary_union([f.geom for f in data.of("water")]).intersection(work)
    buildings = unary_union([f.geom for f in data.of("building") if f.geom.intersects(work)])
    green = unary_union([f.geom for f in data.of("green") if f.geom.intersects(work)])
    squares = [f for f in data.of("square") if f.geom.intersects(work)]
    keep_open = unary_union([f.geom for f in squares if f.tags.get("name") not in fc["house_squares"]])
    bridges = unary_union([f.geom for f in data.of("bridge")] +
                          [f.geom.buffer(6 * k) for f in data.of("highway") if f.tags.get("bridge")])
    new: list[Feature] = []

    # 1. squares that were dense quarters in 1490
    for f in squares:
        if f.tags.get("name") in fc["house_squares"]:
            area = f.geom.buffer(-fc["street_m"] * k / 2, join_style=2)
            c = area.centroid
            market = box(c.x - 18 * k, c.y - 14 * k, c.x + 18 * k, c.y + 14 * k)  # the old market square
            blocks = _cut_with_alleys(area.difference(market), k, rng_for(f.osm_id, seed), fc["alley_spacing_m"])
            for i, b in enumerate(blocks):
                new.append(Feature(f"fill_sq_{f.osm_id}_{i}", {"building": "yes", "generated": "market_quarter"}, b, "building"))

    # 2. quays: houses down to a narrow path at the water
    quay_zone = water.buffer(fc["quay_width_m"] * k).difference(water.buffer(fc["quay_path_m"] * k))
    quay_zone = quay_zone.difference(bridges.buffer(fc["street_m"] * k)).difference(keep_open)
    roads_no_quay = roads_area(data, k, skip_quays=quay_zone)
    quay_free = quay_zone.difference(buildings.buffer(fc["gap_m"] * k)).difference(roads_no_quay).difference(green)
    quay_free = quay_free.intersection(work)
    for i, piece in enumerate(_clean(quay_free, k, fc["min_lot_m2"])):
        new.append(Feature(f"fill_quay_{i}", {"building": "yes", "generated": "quay"}, piece, "building"))

    # 3. other gaps: houses or gardens
    roads = roads_area(data, k)
    taken = unary_union([buildings.buffer(fc["gap_m"] * k), roads, water.buffer(fc["quay_path_m"] * k), keep_open,
                         green, quay_zone] + [f.geom for f in new])
    free = work.difference(taken).intersection(panel)
    for i, piece in enumerate(_clean(free, k, fc["min_gap_m2"])):
        rng = rng_for(f"gap{i}", seed)
        touches_road = piece.buffer(fc["gap_m"] * k * 2).intersects(roads)
        if touches_road and rng.random() < fc["gap_house_share"]:
            new.append(Feature(f"fill_gap_{i}", {"building": "yes", "generated": "gap"}, piece, "building"))
        elif piece.area > fc["min_garden_m2"] * k * k:
            new.append(Feature(f"fill_garden_{i}", {"leisure": "garden", "generated": "orto"}, piece, "green"))
    return new


def trees(data, extra: list[Feature], panel: Polygon, cfg: dict) -> list[tuple[float, float, float, float]]:
    """(x, y, radius, height) tufts scattered over gardens and parks, in mm."""
    tc = cfg["trees"]
    k = 1000.0 / cfg["panel"]["scale"]
    out = []
    for f in list(data.of("green")) + [e for e in extra if e.kind == "green"]:
        g = f.geom.intersection(panel).buffer(-tc["edge_m"] * k)
        if g.is_empty:
            continue
        rng = rng_for("trees" + f.osm_id, cfg["buildings"]["seed"])
        n = int(g.area / (tc["spacing_m"] * k) ** 2)
        if n == 0:
            continue
        x0, y0, x1, y1 = g.bounds
        pts = np.column_stack([rng.uniform(x0, x1, n * 3), rng.uniform(y0, y1, n * 3)])
        placed = 0
        for x, y in pts:
            if placed >= n:
                break
            if g.contains(Point(x, y)):
                r = rng.uniform(tc["radius_min_m"], tc["radius_max_m"]) * k
                out.append((x, y, r, r * rng.uniform(1.0, 1.6)))
                placed += 1
    return out


def _clean(geom, k, min_m2):
    out = []
    for p in polygons(geom):
        p = p.buffer(-1.5 * k, join_style=2).buffer(1.5 * k, join_style=2)  # drop slivers
        for q in polygons(p):
            if q.area >= min_m2 * k * k:
                out.append(q)
    return out


def _cut_with_alleys(geom, k, rng, spacing_m):
    """Cut a large area into blocks with narrow alleys, like a medieval market quarter."""
    x0, y0, x1, y1 = geom.bounds
    cuts = []
    x = x0 + rng.uniform(0.6, 1.0) * spacing_m * k
    while x < x1:
        cuts.append(box(x - 1.5 * k, y0 - 1, x + 1.5 * k, y1 + 1).buffer(0))
        x += rng.uniform(0.7, 1.3) * spacing_m * k
    y = y0 + rng.uniform(0.6, 1.0) * spacing_m * k
    while y < y1:
        cuts.append(box(x0 - 1, y - 1.5 * k, x1 + 1, y + 1.5 * k))
        y += rng.uniform(0.7, 1.3) * spacing_m * k
    return [p for p in polygons(geom.difference(unary_union(cuts))) if p.area > 40 * k * k]
