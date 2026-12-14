"""Figure 1 (fig:stellarator, paper/fig/stellarator-fieldline.pdf): a stellarator cut open, with shaped coils, nested
flux surfaces on the cut face, the heat flow, a magnetic field line B and the GX flux tube along it (radial x, binormal
y, field-line coordinate theta). The surfaces are illustrative (analytic shapes, IOTA = 0.9), not equilibria; no data
are read. Drawn at 1.56 in height.

usage: python -m reproduce.figures.fig_stellarator_only [--out <pdf>]     (default: $STELLARGX_WORK/fig/stellarator-fieldline.pdf)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
import numpy as np

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=str(paths.work("fig", "stellarator-fieldline.pdf")), help="output figure")
OUT = Path(ap.parse_args().out)
OUT.parent.mkdir(parents=True, exist_ok=True)
TEAL, COIL, CUT, HOT, CUR = "#458a92", "#af7946", "#222f44", "#ae3e24", "#6a3d9a"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
R0 = 2.45
CUT_LO, CUT_HI = -0.5 * np.pi, 0.0          # removed wedge of toroidal angle


PH0 = np.pi / 10   # shape phase of the stellarator: the cut face at phi = 0 shows its section tilted by 45 degrees


def sec_stell(phi, theta, scale):
    tilt = 2.5 * (phi + PH0)
    u = 0.80 * scale * np.cos(theta)
    v = 0.46 * scale * np.sin(theta)
    return u * np.cos(tilt) - v * np.sin(tilt), u * np.sin(tilt) + v * np.cos(tilt)


def sec_tok(phi, theta, scale):
    a = 0.62 * scale
    return a * np.cos(theta + 0.35 * np.sin(theta)), 1.5 * a * np.sin(theta)


def surf_stell(phi, theta, scale=1):
    dr, dz = sec_stell(phi, theta, scale)
    radius = R0 + 0.16 * np.cos(5 * (phi + PH0)) + dr
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), dz + 0.15 * np.sin(5 * (phi + PH0))], axis=-1)


def surf_tok(phi, theta, scale=1):
    dr, dz = sec_tok(phi, theta, scale)
    radius = R0 + dr + 0 * phi
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), dz + 0 * phi], axis=-1)


def project(points):
    x, y, z = np.asarray(points).T
    return np.column_stack([x, 0.50 * y + 0.866 * z]), -0.866 * y + 0.50 * z


def removed(phi):
    p = (np.asarray(phi) + np.pi) % (2 * np.pi) - np.pi
    return (p > CUT_LO) & (p < CUT_HI)


def draw(ax, surf, coils):
    faces = []
    phi, theta = np.meshgrid(np.linspace(0, 2 * np.pi, 161), np.linspace(0, 2 * np.pi, 37))
    grid = surf(phi, theta)
    for j in range(grid.shape[0] - 1):
        for i in range(grid.shape[1] - 1):
            if removed(0.5 * (phi[j, i] + phi[j, i + 1])):
                continue
            a, b, c, d = grid[j, i], grid[j, i + 1], grid[j + 1, i + 1], grid[j + 1, i]
            normal = np.cross(d - a, b - a)
            nn = np.linalg.norm(normal)
            if nn == 0:
                continue
            light = np.clip((normal / nn) @ [-0.35, -0.42, 0.83], -1, 1)
            color = np.array(to_rgb(TEAL)) * (0.89 + 0.22 * light)
            xy, depth = project(np.array([a, b, c, d]))
            faces.append((depth.mean(), xy, np.clip(color, 0, 1)))
    angles = np.linspace(0, 2 * np.pi, 97)
    for angle in coils:
        p = (angle + np.pi) % (2 * np.pi) - np.pi
        if CUT_LO - 0.12 <= p <= CUT_HI + 0.12:
            continue
        left = surf(angle - 0.0235, angles, 1.30)
        right = surf(angle + 0.0235, angles, 1.30)
        for a, b, c, d in zip(left[:-1], left[1:], right[1:], right[:-1]):
            xy, depth = project(np.array([a, b, c, d]))
            faces.append((depth.mean(), xy, COIL))
    faces.sort(key=lambda f: f[0])
    ax.add_collection(PolyCollection([f[1] for f in faces], facecolors=[f[2] for f in faces],
                                     edgecolors="face", linewidths=0.16))
    # the cut face at phi = 0 (it faces the viewer): nested flux surfaces
    for scale in [1, 0.76, 0.51, 0.26]:
        xy, _ = project(surf(np.zeros_like(angles), angles, scale))
        ax.fill(xy[:, 0], xy[:, 1], facecolor="#deeeed", edgecolor=TEAL, lw=0.6, zorder=3)
    ax.set(xlim=(-3.55, 3.75), ylim=(-2.35, 2.25))
    ax.axis("off")


def on_face(surf, theta, scale):
    xy, _ = project(surf(np.zeros(1), np.atleast_1d(theta), scale))
    return xy[0]


import matplotlib.patheffects as pe

INK = "#1b1b1b"
IOTA = 0.9      # illustrative rotational transform of the drawn field line
STROKE = [pe.withStroke(linewidth=2.0, foreground="white")]


def arrow(ax, pts, color, lw=0.9, ms=6):
    ax.plot(pts[:-2, 0], pts[:-2, 1], color=color, lw=lw, zorder=7, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-3], zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(3.42, 1.56))
sa = fig.add_axes([0.13, 0.0, 0.74, 1.0], aspect="equal")
# stellarator: 10 shaped coils; heat flow on the cut face; the GX flux tube along a field line
draw(sa, surf_stell, np.arange(10) * np.pi / 5)
sa.set_ylim(-2.35, 2.45)
p0 = on_face(surf_stell, 0.0, 0.0)
edge = on_face(surf_stell, 0.35, 2.3)            # heat flow: from the axis outward, up and to the right
sa.annotate("", xy=edge, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=HOT, lw=1.2, mutation_scale=7), zorder=6)
t = sa.text(edge[0] - 0.12, edge[1] + 0.1, "Heat flow", color=INK, fontsize=6.5, ha="right", va="bottom", zorder=9)
t.set_path_effects(STROKE)
TH, SC, PH_END = -1.6, 0.76, -0.95
# Labels in INK. The field line through the tube is drawn as a thin line across the open wedge (to PH_FL), and the GX
# flux tube is the thick segment of it next to the cut face (to PH_TUBE). PH_END is unused (an earlier layout).
PH_TUBE, PH_FL = -0.42, -1.42
LBL_COIL, LBL_PLASMA = (1.0, 2.3), (-3.25, -1.45)
# After the wedge the same field line continues around the torus (to PH_FL2), drawn over the plasma; the B arrow is at
# its far end.
PH_FL2 = -1.42 - 2.3
ph = np.linspace(0.0, PH_FL2, 600)
xy, _ = project(surf_stell(ph, TH - (2.5 - IOTA) * ph, SC))
halo = [pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()]
sa.plot(xy[:-4, 0], xy[:-4, 1], color=CUT, lw=0.9, zorder=6.8, solid_capstyle="round", path_effects=halo)
sa.annotate("", xy=xy[-1], xytext=xy[-5], zorder=7, arrowprops=dict(arrowstyle="-|>", color=CUT, lw=0.8,
            mutation_scale=7, shrinkA=0, shrinkB=0))
k = int(np.searchsorted(-ph, -PH_FL))
sa.text(xy[k, 0] + 0.05, xy[k, 1] - 0.12, "Field line " r"$\mathbf{B}$", fontsize=6.5, ha="center", va="top",
        color=INK, zorder=9)
nt = int(np.searchsorted(-ph, -PH_TUBE))
sa.plot(xy[:nt, 0], xy[:nt, 1], color=CUT, lw=2.6, solid_capstyle="butt", zorder=7,
        path_effects=[pe.Stroke(linewidth=3.4, foreground="white"), pe.Normal()])
print("field line end", xy[-1])
tube_mid = xy[nt // 2]
tube = on_face(surf_stell, TH, SC)
sa.plot(*tube, marker="o", ms=2.6, mec="white", mew=0.4, mfc=CUT, zorder=8)
# radial x and binormal y at the tube, in the cut face; theta runs along the tube
ex = on_face(surf_stell, TH, SC + 0.05) - tube; ex /= np.hypot(*ex)
ey = on_face(surf_stell, TH + 0.05, SC) - tube; ey /= np.hypot(*ey)
for e, lab in ((ex, "$x$"), (ey, "$y$")):
    tip = tube + 0.6 * e
    sa.annotate("", xy=tip, xytext=tube, zorder=8, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7,
                mutation_scale=5, shrinkA=0, shrinkB=0))
    t = sa.text(*(tip + 0.22 * e), lab, fontsize=6.5, ha="center", va="center", color=INK, zorder=9)
    t.set_path_effects(STROKE)
print("tube", tube, "end", xy[-1], "x", ex, "y", ey)
sa.annotate("GX flux tube\n" r"(along $\theta$)", xy=tube_mid, xytext=(3.05, -1.45), ha="center", va="top", fontsize=6.5,
            linespacing=0.95, color=INK, zorder=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=1))

# labels for the coils and plasma, placed next to them without leader lines
sa.text(LBL_COIL[0], LBL_COIL[1], "Shaped coils", fontsize=6.5, color=INK, ha="left", va="center", zorder=9)
sa.text(LBL_PLASMA[0], LBL_PLASMA[1], "Plasma", fontsize=6.5, color=INK, ha="left", va="center", zorder=9)
fig.savefig(OUT)
