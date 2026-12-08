"""Oblique preview from a height map (how the relief reads from the side, D5)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource


def render(hm: np.ndarray, px_per_mm: float, path: str, elev=30, azim=-75, step=2, river_top=None):
    z = hm[::step, ::step]
    h, w = z.shape
    X, Y = np.meshgrid(np.arange(w) * step / px_per_mm, -np.arange(h) * step / px_per_mm)
    base = np.ones(z.shape + (3,)) * np.array([0.93, 0.91, 0.86])
    if river_top is not None:
        base[z <= river_top + 0.01] = [0.72, 0.78, 0.78]
    ls = LightSource(azdeg=315, altdeg=30)
    rgb = ls.shade_rgb(base, z, vert_exag=1, blend_mode="soft")
    fig = plt.figure(figsize=(12, 9), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((w, h, max(z.max(), 1) * px_per_mm / step))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("#2b2b2b")
    fig.patch.set_facecolor("#2b2b2b")
    plt.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
