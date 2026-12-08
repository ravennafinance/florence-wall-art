"""Code-built landmark inserts (D8, D9).

Each landmark is built from its OSM footprint plus a few parametric parts (domes, towers,
pitched roofs), set in 1490. Heights are real metres, compressed above a threshold (D5).
The insert has a 1 mm plug that sits in a matching socket in the tile, so it only fits one way.
A landmark can be swapped for your own model with `source = "path/to/model.stl"` (D9).
"""
from __future__ import annotations

import math

import numpy as np
import trimesh
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from .model import compress_height, extrude, levels
from .osm import polygons

PLUG_MM = 1.0
CLEARANCE_MM = 0.15


def _axis(poly):
    """Long axis of a footprint: (west end point, unit direction pointing east-ish, length)."""
    r = poly.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    d = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    L = float(np.hypot(*d))
    u = d / L
    if u[0] < 0:
        u = -u
    centre = c.mean(axis=0)
    return centre - u * L / 2, u, L


def _ngon(cx, cy, r, n=8, rot=22.5):
    return Polygon([(cx + r * math.cos(math.radians(rot + i * 360 / n)),
                     cy + r * math.sin(math.radians(rot + i * 360 / n))) for i in range(n)])


class Builder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.k = 1000.0 / cfg["panel"]["scale"]
        lc = cfg["landmarks"]
        self.start, self.cap = lc["compress_above_mm"], lc["height_cap_mm"]
        self.ground = levels(cfg).ground_top
        self.meshes: list[trimesh.Trimesh] = []

    def z(self, h_m: float) -> float:
        return self.ground + compress_height(h_m * self.k, self.start, self.cap)

    def prism(self, poly, h0_m, h1_m):
        z0 = self.ground - PLUG_MM if h0_m <= 0 else self.z(h0_m)
        self.meshes += extrude(poly, z0, self.z(h1_m))

    def pitched(self, poly, h_m, pitch=25, max_m=12):
        """Pitched roof as print-layer steps over a whole footprint."""
        z = self.z(h_m)
        dz = 0.2
        inset = dz / math.tan(math.radians(pitch))
        top = z + max_m * self.k
        i = 1
        while z < top:
            p = poly.buffer(-inset * i, join_style=2)
            if p.is_empty or p.area < 0.05:
                break
            self.meshes += extrude(p, z, z + dz)
            z += dz
            i += 1

    def dome(self, cx, cy, r_m, h0_m, h1_m, n=8, rot=22.5):
        """Octagonal pointed dome (Brunelleschi): radius shrinks with a pointed-arch profile."""
        z0, z1 = self.z(h0_m), self.z(h1_m)
        steps = max(int((z1 - z0) / 0.2), 4)
        R = r_m * self.k
        for i in range(steps):
            f = (i + 0.5) / steps
            rr = R * math.sqrt(max(1 - f ** 1.6, 0.0)) ** 0.9
            if rr < 0.3:
                break
            self.meshes += extrude(_ngon(cx, cy, rr, n, rot), z0 + i * (z1 - z0) / steps, z0 + (i + 1) * (z1 - z0) / steps)

    def tower(self, cx, cy, w_m, d_m, h0_m, h1_m, angle=0.0, battlements=True):
        t = rotate(box(cx - w_m * self.k / 2, cy - d_m * self.k / 2, cx + w_m * self.k / 2, cy + d_m * self.k / 2), angle, origin=(cx, cy))
        self.prism(t, h0_m, h1_m)
        if battlements:
            gall = t.buffer(0.6 * self.k, join_style=2)
            self.meshes += extrude(gall, self.z(h1_m) - 0.8, self.z(h1_m) + 0.4)


def build(name: str, spec: dict, footprint, cfg: dict) -> trimesh.Trimesh | None:
    b = Builder(cfg)
    k = b.k
    fp = unary_union(polygons(footprint))
    if fp.is_empty:
        return None
    a0, u, L = _axis(fp.minimum_rotated_rectangle if fp.geom_type == "MultiPolygon" else fp)
    at = lambda frac, side=0.0: (a0 + u * L * frac + np.array([-u[1], u[0]]) * side * k)
    angle = math.degrees(math.atan2(u[1], u[0]))
    kind = spec.get("model", "block")
    if "clip_axis" in spec:  # e.g. Palazzo Pitti: only the central block stood in 1490
        f0, f1 = spec["clip_axis"]
        w = np.array([-u[1], u[0]]) * 1000
        p0, p1 = a0 + u * L * f0, a0 + u * L * f1
        fp = fp.intersection(Polygon([p0 - w, p1 - w, p1 + w, p0 + w]))
        a0, u, L = _axis(fp)
    H = spec.get("height_m", 20)

    if kind == "duomo":
        # aisles and tribunes, a taller nave down the middle, the drum and dome over the crossing
        nave = spec.get("nave_m", 42)
        b.prism(fp, 0, spec.get("aisle_m", 28))
        da = spec.get("dome_at", 0.68)
        side = np.array([-u[1], u[0]]) * 10 * k
        n0, n1 = a0, a0 + u * L * da
        nave_strip = Polygon([n0 - side, n1 - side, n1 + side, n0 + side]).intersection(fp)
        b.prism(nave_strip, spec.get("aisle_m", 28), nave)
        b.pitched(nave_strip, nave, pitch=28, max_m=8)
        cx, cy = at(da)
        rot = angle + 22.5
        b.prism(_ngon(cx, cy, 27 * k, 8, rot), spec.get("aisle_m", 28), 55)
        b.dome(cx, cy, 27, 55, 91, rot=rot)
        b.prism(_ngon(cx, cy, 4.5 * k, 8, rot), 88, 107)
        b.dome(cx, cy, 3.2, 107, 114, rot=rot)
    elif kind == "baptistery":
        b.prism(fp, 0, 26)
        b.pitched(fp, 26, pitch=22, max_m=8)
        c = fp.centroid
        b.prism(_ngon(c.x, c.y, 2.5 * k), 30, 34)
    elif kind == "palazzo_vecchio":
        b.prism(fp, 0, 33)
        b.meshes += extrude(fp.buffer(0.7 * k, join_style=2).difference(fp.buffer(-2.5 * k, join_style=2)),
                            b.z(33) - 0.6, b.z(36))  # projecting gallery with crenellations
        b.pitched(fp.buffer(-3 * k, join_style=2), 33, pitch=20, max_m=4)
        tx, ty = at(spec.get("tower_at", 0.5), spec.get("tower_side_m", 0.0))
        b.tower(tx, ty, 8, 8, 0, spec.get("tower_m", 94), angle)
        b.prism(rotate(box(tx - 2.5 * k, ty - 2.5 * k, tx + 2.5 * k, ty + 2.5 * k), angle, origin=(tx, ty)),
                spec.get("tower_m", 94), spec.get("tower_m", 94) + 6)
    elif kind == "tower_block":
        b.prism(fp, 0, H)
        b.pitched(fp, H, pitch=22, max_m=4)
        tx, ty = at(spec.get("tower_at", 0.1), spec.get("tower_side_m", 0.0))
        b.tower(tx, ty, spec.get("tower_w_m", 7), spec.get("tower_w_m", 7), 0, spec.get("tower_m", 57), angle)
    elif kind == "church":
        b.prism(fp, 0, H)
        b.pitched(fp, H, pitch=spec.get("pitch", 26), max_m=14)
    elif kind == "tower":
        b.prism(fp, 0, H)
        b.pitched(fp, H, pitch=40, max_m=6)
    elif kind == "bridge":
        return None  # the Ponte Vecchio shops are built from OSM in the tile builder
    else:
        b.prism(fp, 0, H)
        b.pitched(fp, H, pitch=22, max_m=5)
    if not b.meshes:
        return None
    from .model import solid_union
    return solid_union(b.meshes)
