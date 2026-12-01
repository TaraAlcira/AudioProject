"""
Original flat-style larynx illustrations for the demo, one per diagnosis.
Left: where the larynx sits (side view of the head). Right: the vocal folds seen from above
(laryngoscope view), labelled, with the change each disorder makes.

Usage:  python lib/larynx_art.py         writes assets/folds/<diagnosis>.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyArrowPatch, Polygon  # noqa: E402
from scipy.interpolate import splev, splprep  # noqa: E402

COLOR = {"healthy": "#1E9E6A", "recurrent_laryngeal_paralysis": "#C8323C", "laryngitis": "#E07A1F",
         "hyperfunctional_dysphonia": "#7342B8", "functional_dysphonia": "#2F64C4",
         "psychogenic_dysphonia": "#13897F"}
INK, MUTED = "#1B2333", "#6B7280"
SKIN, SKIN_EDGE = "#F7D9C8", "#B97560"
WALL, WALL_DARK, RIM = "#B9503D", "#8A3427", "#E7906F"
FALSE_F, FOLD, FOLD_EDGE = "#D4655A", "#F6ECE3", "#C7A595"
ARY, AIRWAY = "#E9A189", "#2A0E0B"

CX, CY, R = 19.0, 6.0, 5.0          # centre and radius of the laryngoscope view


def smooth(pts, n=200, closed=False):
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, per=closed, k=3)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.column_stack([x, y])


def S(pts):
    """Laryngoscope local coordinates (-1..1) to figure coordinates."""
    pts = np.asarray(pts, float)
    return np.column_stack([CX + R * pts[:, 0], CY + R * pts[:, 1]])


def poly(ax, pts, fc, ec="none", lw=1.0, z=1, alpha=1.0):
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, joinstyle="round"))


# ----------------------------------------------------------------------------------------------
# Side view: where the larynx is
# ----------------------------------------------------------------------------------------------
def draw_head(ax, colour):
    head = smooth([(2.2, 0.0), (2.3, 3.6), (1.7, 6.6), (2.1, 9.4), (3.9, 11.2), (6.1, 11.3), (7.7, 10.3),
                   (8.0, 8.9), (8.9, 7.7), (8.25, 7.15), (8.35, 6.55), (8.1, 6.05), (8.25, 5.45), (7.7, 4.75),
                   (6.2, 4.35), (5.95, 2.0), (6.0, 0.0)], n=300)
    poly(ax, head, SKIN, SKIN_EDGE, 1.6, z=1)
    # airway: nose/mouth -> pharynx -> larynx -> trachea (front); oesophagus behind
    pharynx = smooth([(7.6, 7.35), (6.4, 7.5), (5.15, 7.2), (4.75, 5.6), (4.8, 3.6), (4.95, 3.0)], n=120)
    pharynx_back = smooth([(4.95, 3.0), (4.25, 3.6), (4.1, 5.6), (4.35, 7.6), (5.2, 8.0), (6.4, 8.05), (7.7, 7.9)],
                          n=120)
    poly(ax, np.vstack([pharynx, pharynx_back]), "#EBA08C", SKIN_EDGE, 1.0, z=2)
    poly(ax, [(3.75, 0), (3.85, 3.1), (4.45, 3.1), (4.5, 0)], "#E8C4A6", SKIN_EDGE, 1.0, z=2)   # oesophagus
    poly(ax, [(4.6, 0), (4.65, 2.75), (5.6, 2.75), (5.65, 0)], "#F3E3D6", SKIN_EDGE, 1.0, z=3)  # trachea
    for y in np.arange(0.35, 2.6, 0.45):
        ax.plot([4.66, 5.62], [y, y + .05], color=SKIN_EDGE, lw=.8, zorder=4)
    tongue = smooth([(5.4, 5.6), (6.0, 6.75), (7.3, 6.85), (7.9, 6.3), (7.0, 5.6)], closed=True)
    poly(ax, tongue, "#DA7466", SKIN_EDGE, 1.0, z=3)
    ax.add_patch(Ellipse((5.15, 3.05), 1.25, .55, fc="#F3E3D6", ec=SKIN_EDGE, lw=1, zorder=4))   # larynx
    ax.plot([4.62, 5.68], [3.05, 3.05], color=INK, lw=1.4, zorder=5)                          # vocal folds
    ax.add_patch(Circle((5.15, 3.05), .95, fc="none", ec=colour, lw=2.4, ls=(0, (3, 2)), zorder=6))
    ax.text(5.0, -0.55, "Where: the larynx", ha="center", va="top", fontsize=15, color=MUTED,
            fontweight="bold")
    return (5.15, 3.05)


# ----------------------------------------------------------------------------------------------
# Laryngoscope view
# ----------------------------------------------------------------------------------------------
def fold_shape(side, medial_post=0.0, bow=0.0, lateral=0.2, wavy=0.0):
    """One true vocal fold (side=-1 left, +1 right), front at the top (anterior commissure)."""
    t = np.linspace(0, 1, 60)
    front, back = 0.44, -0.44
    y = front + (back - front) * t
    med = side * (medial_post * t + bow * np.sin(np.pi * t)) + side * wavy * np.sin(9 * np.pi * t) * np.sin(np.pi * t)
    lat = side * (lateral * np.sin(np.pi * (0.12 + 0.6 * t)) + 0.012) + 0.8 * med
    medial = np.column_stack([med, y])
    lateral_edge = np.column_stack([lat, y])[::-1]
    return np.vstack([medial, lateral_edge])


def false_fold(side, medial=0.30):
    pts = [(side * (medial * 0.25), 0.47), (side * medial, 0.0), (side * (medial + 0.03), -0.42),
           (side * 0.56, -0.40), (side * 0.6, 0.0), (side * 0.48, 0.44)]
    return smooth(pts, n=120, closed=True)


def draw_scope(ax, diagnosis, colour, text=True):
    ax.add_patch(Circle((CX, CY), R, fc=WALL_DARK, ec="#5E2119", lw=3, zorder=1))
    ax.add_patch(Circle((CX, CY), R * .965, fc=WALL, ec="none", zorder=1))
    inlet = smooth([(0, 0.62), (-0.5, 0.56), (-0.66, 0.0), (-0.5, -0.6), (-0.18, -0.8), (0.18, -0.8),
                    (0.5, -0.6), (0.66, 0.0), (0.5, 0.56)], closed=True)
    poly(ax, S(inlet), "#9C3A2C", RIM, 7, z=2)

    hyper = diagnosis == "hyperfunctional_dysphonia"
    for side in (-1, 1):
        poly(ax, S(false_fold(side, 0.13 if hyper else 0.30)), FALSE_F, "#A8443A", 1.2, z=3)

    # glottis (dark airway) underneath the true folds
    if diagnosis == "recurrent_laryngeal_paralysis":
        poly(ax, S([(0, 0.44), (-0.05, -0.46), (0.22, -0.46)]), AIRWAY, z=4)
    fc, ec, kw = FOLD, FOLD_EDGE, dict(L={}, R={})
    if diagnosis == "recurrent_laryngeal_paralysis":
        kw["R"] = dict(medial_post=0.14, bow=0.08, lateral=0.17)
    elif diagnosis == "laryngitis":
        fc, ec = "#F0AFA1", "#C2574C"
        kw["L"] = kw["R"] = dict(lateral=0.3, wavy=0.006)
    for side, key in ((-1, "L"), (1, "R")):
        poly(ax, S(fold_shape(side, **kw[key])), fc, ec, 1.3, z=5)
    if diagnosis != "recurrent_laryngeal_paralysis":      # closed folds: the line where they meet
        ax.plot(*S([(0, 0.44), (0, -0.44)]).T, color="#5E2119", lw=1.6, zorder=6)
    if diagnosis == "laryngitis":
        rng = np.random.default_rng(3)
        for side in (-1, 1):
            for _ in range(5):
                y0 = rng.uniform(-0.3, 0.3)
                xs = side * np.linspace(0.06, rng.uniform(0.18, 0.27), 12)
                ys = y0 + 0.03 * np.sin(np.linspace(0, 3, 12) + rng.uniform(0, 3))
                ax.plot(*S(np.column_stack([xs, ys])).T, color="#C0392B", lw=.9, alpha=.75, zorder=6)
    if hyper:   # false folds drawn again on top, overlapping the true folds
        for side in (-1, 1):
            poly(ax, S(false_fold(side, 0.13)), FALSE_F, "#A8443A", 1.2, z=7)
            a = S([(side * 0.52, 0.02), (side * 0.25, 0.02)])
            ax.add_patch(FancyArrowPatch(a[0], a[1], arrowstyle="-|>", mutation_scale=16, color="white",
                                         lw=2.4, zorder=8))
    if diagnosis == "recurrent_laryngeal_paralysis":
        for y in (-0.28, 0.0, 0.24):
            x = 0.035 + 0.06 * (0.44 - y) / 0.88 + 0.04 * np.sin(np.pi * (0.44 - y) / 0.88)
            a = S([(x, y - 0.1), (x, y + 0.06)])
            ax.add_patch(FancyArrowPatch(a[0], a[1], arrowstyle="-|>", mutation_scale=12, color="#8FD3F4",
                                         lw=2.2, zorder=8))
    for side in (-1, 1):   # arytenoids at the back
        e = S([(side * 0.19, -0.6)])[0]
        ax.add_patch(Ellipse(e, R * .26, R * .2, fc=ARY, ec="#B5604A", lw=1.2, zorder=6))
    epi_top = smooth([(-0.62, 0.6), (-0.3, 0.83), (0, 0.88), (0.3, 0.83), (0.62, 0.6)], n=80)
    epi_bot = smooth([(0.5, 0.6), (0.25, 0.68), (0, 0.7), (-0.25, 0.68), (-0.5, 0.6)], n=80)
    poly(ax, S(np.vstack([epi_top, epi_bot])), "#F2A57F", "#B5604A", 1.3, z=6)
    if not text:
        return
    ax.text(CX, CY + R + 1.05, "Vocal folds seen from above", ha="center", va="bottom", fontsize=15,
            color=MUTED, fontweight="bold")
    ax.text(CX, CY - R - 0.25, "back", ha="center", va="top", fontsize=12, color=MUTED)
    ax.text(CX, CY + R + 0.05, "front", ha="center", va="bottom", fontsize=12, color=MUTED)


def label(ax, xy_local, text, y_text, colour=INK, bold=False):
    p = S([xy_local])[0]
    tx = CX + R + 1.0
    ax.annotate(text, xy=p, xytext=(tx, y_text), fontsize=15, color=colour,
                fontweight="bold" if bold else "normal", va="center",
                arrowprops=dict(arrowstyle="-", color=colour if bold else "#9CA3AF", lw=1.1,
                                shrinkA=0, shrinkB=2, connectionstyle="angle,angleA=0,angleB=60,rad=6"), zorder=10)


CALLOUT = {
    "recurrent_laryngeal_paralysis": ((0.09, -0.15), "Gap stays open:\nair leaks"),
    "laryngitis": ((0.2, 0.05), "Swollen,\ninflamed folds"),
    "hyperfunctional_dysphonia": ((0.3, -0.15), "False folds\nsqueeze in"),
    "functional_dysphonia": ((0.0, -0.1), "Structurally\nnormal"),
    "psychogenic_dysphonia": ((0.0, -0.1), "Structurally\nnormal"),
    "healthy": ((0.0, -0.1), "Folds close\nfully"),
}


def draw(diagnosis, path):
    colour = COLOR[diagnosis]
    fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=170)
    ax.set_xlim(0.5, 32.5)
    ax.set_ylim(-1.3, 13.2)
    ax.set_aspect("equal")
    ax.axis("off")
    lx, ly = draw_head(ax, colour)
    draw_scope(ax, diagnosis, colour)
    for sgn in (1, -1):      # zoom lines from the larynx to the close-up
        ang = np.deg2rad(150 if sgn > 0 else 210)
        ax.plot([lx + .95 * np.cos(np.deg2rad(60 if sgn > 0 else -60)), CX + R * np.cos(ang)],
                [ly + .95 * np.sin(np.deg2rad(60 if sgn > 0 else -60)), CY + R * np.sin(ang)],
                color=colour, lw=1.2, ls=(0, (3, 2)), zorder=0)
    label(ax, (0.3, 0.78), "Epiglottis", 10.4)
    label(ax, (0.5, 0.25), "False vocal fold", 8.7)
    label(ax, (0.22, 0.12) if diagnosis != "hyperfunctional_dysphonia" else (0.1, 0.3), "True vocal fold", 7.0)
    label(ax, (0.27, -0.62), "Arytenoid", 1.6)
    pt, text = CALLOUT[diagnosis]
    label(ax, pt, text, 4.3, colour=colour, bold=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def draw_close_up(diagnosis, path):
    """Only the laryngoscope view, no labels (for the landing page)."""
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=170)
    ax.set_xlim(CX - R - .2, CX + R + .2)
    ax.set_ylim(CY - R - .2, CY + R + .2)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_scope(ax, diagnosis, COLOR[diagnosis], text=False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).absolute().parent.parent / "assets" / "folds"
    out.mkdir(parents=True, exist_ok=True)
    for d in COLOR:
        draw(d, out / f"{d}.png")
        draw_close_up(d, out / f"closeup_{d}.png")
        print("wrote", out / f"{d}.png", "and", out / f"closeup_{d}.png")
