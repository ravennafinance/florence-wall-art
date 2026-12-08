"""Quick top-down preview with grazing light, no Blender needed.

Rasterises the extruded polygons into a height map and hill-shades it, which is close
to how a light-toned relief looks on a wall with light from the top left.
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath


ROLE_CODES = {"ground": 0, "river": 1, "green": 2, "buildings": 3, "landmark": 4}


def heightmap(heights, bounds, px_per_mm: float = 4.0, with_roles: bool = False):
    minx, miny, maxx, maxy = bounds
    w = int((maxx - minx) * px_per_mm)
    h = int((maxy - miny) * px_per_mm)
    hm = np.zeros((h, w), dtype=np.float32)
    rm = np.zeros((h, w), dtype=np.uint8)
    for item in heights:
        poly, z = item[0], item[1]
        code = ROLE_CODES.get(item[2] if len(item) > 2 else "ground", 0)
        bx0, by0, bx1, by1 = poly.bounds
        i0 = max(int((bx0 - minx) * px_per_mm), 0); i1 = min(int((bx1 - minx) * px_per_mm) + 1, w)
        j0 = max(int((by0 - miny) * px_per_mm), 0); j1 = min(int((by1 - miny) * px_per_mm) + 1, h)
        if i1 <= i0 or j1 <= j0:
            continue
        xs = minx + (np.arange(i0, i1) + 0.5) / px_per_mm
        ys = miny + (np.arange(j0, j1) + 0.5) / px_per_mm
        X, Y = np.meshgrid(xs, ys)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        inside = MplPath(np.asarray(poly.exterior.coords)).contains_points(pts)
        for ring in poly.interiors:
            inside &= ~MplPath(np.asarray(ring.coords)).contains_points(pts)
        inside = inside.reshape(X.shape)
        block = hm[j0:j1, i0:i1]
        win = inside & (z >= block)
        block[win] = z
        rm[j0:j1, i0:i1][win] = code
    if with_roles:
        return hm[::-1], rm[::-1]
    return hm[::-1]  # north up


def shade(hm: np.ndarray, px_per_mm: float, azimuth=315.0, altitude=25.0) -> np.ndarray:
    """Hillshade plus cast shadows from a low sun, values 0..1."""
    dy, dx = np.gradient(hm, 1.0 / px_per_mm)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    # cast shadows: march toward the light
    shadow = np.zeros_like(hm, dtype=bool)
    step_x, step_y = -np.sin(az), np.cos(az)  # light direction in image coords (row down)
    rise = np.tan(alt) / px_per_mm
    H, W = hm.shape
    for s in range(1, int(60 * px_per_mm)):
        ox, oy = int(round(-step_x * s)), int(round(-step_y * s))
        shifted = np.full_like(hm, -1e9)
        ys0, ys1 = max(0, oy), min(H, H + oy)
        xs0, xs1 = max(0, ox), min(W, W + ox)
        shifted[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox] = hm[ys0:ys1, xs0:xs1]
        shadow |= shifted > hm + s * rise * px_per_mm / px_per_mm * 1.0
    out = np.clip(hs, 0, 1)
    out = np.where(shadow, out * 0.55, out)
    return out
