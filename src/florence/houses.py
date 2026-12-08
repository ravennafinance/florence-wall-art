"""Split OSM building blocks into individual houses with pitched roofs (D1, D10).

OSM often draws a whole Florentine block as one building. From above, the city reads as a
jumble of separate roofs, so each block is cut into a ring of house plots along the street,
with the ridge running parallel to the street. Big interiors get a second, lower ring, and
what is left becomes a courtyard.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from .osm import polygons


def rng_for(key: str, seed: int) -> np.random.Generator:
    h = int.from_bytes(hashlib.sha1(f"{seed}:{key}".encode()).digest()[:8], "big")
    return np.random.default_rng(h)


def _cut_lines(ring_coords, depth: float, rng, w_min: float, w_max: float, inward_sign: float):
    """Lines perpendicular to the street front, every few metres along the ring."""
    pts = np.asarray(ring_coords)
    cuts = []
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        L = float(np.hypot(*seg))
        if L < 1e-6:
            continue
        t = seg / L
        n = np.array([-t[1], t[0]]) * inward_sign
        # always cut at the corner, along the edge normal
        cuts.append(LineString([a - n * 1.0, a + n * (depth * 1.6)]))
        s = rng.uniform(w_min, w_max)
        while s < L - w_min * 0.6:
            p = a + t * s
            cuts.append(LineString([p - n * 1.0, p + n * (depth * 1.6)]))
            s += rng.uniform(w_min, w_max)
    return cuts


def split_block(poly: Polygon, k: float, cfg: dict, key: str, level: int = 0) -> list[tuple[Polygon, Polygon, float]]:
    """Return (plot, roof_band, height_factor) triples. roof_band is the strip whose midline is the ridge."""
    hc = cfg["houses"]
    rng = rng_for(f"{key}:{level}", cfg["buildings"]["seed"])
    depth = rng.uniform(hc["depth_min_m"], hc["depth_max_m"]) * k
    if poly.area < hc["min_block_m2"] * k * k or min(_dims(poly)) < 1.6 * depth:
        return [(poly, poly, 1.0)]
    inner = poly.buffer(-depth, join_style=2)
    band = poly.difference(inner) if not inner.is_empty else poly
    # orientation: exterior CCW -> inward normal is to the left
    ext = poly.exterior
    sign = 1.0 if ext.is_ccw else -1.0
    cuts = _cut_lines(ext.coords, depth, rng, hc["width_min_m"] * k, hc["width_max_m"] * k, sign)
    for hole in poly.interiors:
        s = -1.0 if hole.is_ccw else 1.0
        cuts += _cut_lines(hole.coords, depth, rng, hc["width_min_m"] * k, hc["width_max_m"] * k, s)
    pieces = polygonize(unary_union([band.boundary] + [c.intersection(band.buffer(0.01)) for c in cuts]))
    out = []
    for p in pieces:
        if not band.contains(p.representative_point()):
            continue
        out.append((p, band, 1.0))
    if not out:
        out = [(band, band, 1.0)]
    min_court = cfg["buildings"]["min_courtyard_m2"] * k * k
    for q in polygons(inner):
        if level == 0 and q.area > hc["second_ring_m2"] * k * k:
            out += [(a, b, f * hc["inner_height_factor"]) for a, b, f in split_block(q, k, cfg, key, level + 1)]
        elif q.area < min_court:
            out.append((q, q, hc["inner_height_factor"]))  # too small to be a courtyard: fill it
        # else: leave open as a courtyard
    return out


def _dims(poly: Polygon) -> tuple[float, float]:
    r = poly.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)
    a = float(np.hypot(*(c[1] - c[0])))
    b = float(np.hypot(*(c[2] - c[1])))
    return a, b


def roof_layers(plot: Polygon, band: Polygon, z0: float, cfg: dict, k: float, pitch: float | None = None):
    """Pitched roof as thin stacked layers: each layer is the roof band shrunk inward, clipped
    to the plot. The band shrinks from both long sides, so the ridge follows the street."""
    hc = cfg["houses"]
    dz = hc["roof_layer_mm"]
    inset = dz / math.tan(math.radians(pitch or hc["roof_pitch_deg"]))
    layers = []
    z = z0
    i = 1
    while True:
        b = band.buffer(-inset * i, join_style=2)
        if b.is_empty:
            break
        part = b.intersection(plot)
        if part.is_empty or part.area < 0.05:
            break
        layers.append((part, z, z + dz))
        z += dz
        i += 1
        if z - z0 >= hc["roof_max_height_m"] * k or i > 200:
            break
    return layers
