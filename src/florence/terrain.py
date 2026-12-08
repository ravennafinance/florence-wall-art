"""Terrain from an elevation model (D10), as stacked contour terraces like an architect's model.

The Copernicus GLO-30 model is a surface model: it includes rooftops and trees. A wide grey
opening (minimum then maximum filter) removes buildings, then a blur smooths what is left.
Heights are measured from the riverbank level, and quantised into terraces of `step_mm`.
"""
from __future__ import annotations

import numpy as np
from matplotlib import contour as mcontour  # noqa: F401  (backend-free contour generation)
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, grey_opening
from shapely.geometry import Polygon
from shapely.ops import unary_union


class Terrain:
    def __init__(self, dem_path: str, cfg: dict, bounds, res_mm: float = 5.0):
        import tifffile
        tc, p = cfg["terrain"], cfg["panel"]
        self.k = 1000.0 / p["scale"]
        self.step = tc["step_mm"]
        a = tifffile.imread(dem_path).astype(np.float32)
        lat0, lon0 = tc["dem_top_lat"], tc["dem_left_lon"]
        to_ll = Transformer.from_crs(p["crs"], "EPSG:4326", always_xy=True)
        to_xy = Transformer.from_crs("EPSG:4326", p["crs"], always_xy=True)
        cx, cy = to_xy.transform(p["center_lon"], p["center_lat"])
        x0, y0, x1, y1 = bounds
        self.xs = np.arange(x0, x1 + res_mm, res_mm)
        self.ys = np.arange(y0, y1 + res_mm, res_mm)
        X, Y = np.meshgrid(self.xs, self.ys)
        lon, lat = to_ll.transform(cx + X / self.k, cy + Y / self.k)
        r = np.clip(np.round((lat0 - lat) * 3600 - 0.5).astype(int), 0, a.shape[0] - 1)
        c = np.clip(np.round((lon - lon0) * 3600 - 0.5).astype(int), 0, a.shape[1] - 1)
        z = a[r, c]
        win = max(int(tc["open_m"] * self.k / res_mm), 3)
        z = grey_opening(z, size=(win, win))
        z = gaussian_filter(z, tc["blur_m"] * self.k / res_mm)
        z = (z - tc["base_m"]) * self.k * tc["exaggeration"]
        self.z = np.clip(z, 0, None)  # metres above the riverbank, as mm on the print

    def level(self, x: float, y: float) -> float:
        """Terrace height (mm) at a point."""
        i = int(np.clip(np.searchsorted(self.ys, y), 0, len(self.ys) - 1))
        j = int(np.clip(np.searchsorted(self.xs, x), 0, len(self.xs) - 1))
        return float(np.floor(self.z[i, j] / self.step) * self.step)

    def terraces(self) -> list[tuple[float, object]]:
        """(height, polygon) for every terrace level above zero: the area at or above that height."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out = []
        top = self.z.max()
        lv = self.step
        while lv <= top:
            fig = plt.figure()
            cs = plt.contourf(self.xs, self.ys, self.z, levels=[lv, top + 1])
            polys = []
            for path in cs.get_paths():
                for ring_set in [path.to_polygons()]:
                    rings = [Polygon(r) for r in ring_set if len(r) >= 4]
                    if not rings:
                        continue
                    shell, holes = rings[0], rings[1:]
                    polys.append(shell.difference(unary_union(holes)) if holes else shell)
            plt.close(fig)
            g = unary_union([p.buffer(0) for p in polys]).simplify(1.0)
            if not g.is_empty:
                out.append((lv, g))
            lv += self.step
        return out
