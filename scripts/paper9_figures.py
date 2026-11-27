"""Figures for the manuscript, drawn from recorded result files only. Run: python paper9_figures.py OUTDIR"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"
OUTDIR = Path(sys.argv[1])
OUTDIR.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#dddcd6"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
STATES = ["Nevada", "Arizona", "California", "Utah"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_map():
    import paper9_a18_border_draws_labelscale as a18  # PART defaults to a no-op guard below
    y, st, lat, lon, ok, _, _, _ = a18.state_setup()
    wl, bl, yw, yb, _, _, _ = a18.bc_setup()
    off = a18.BND.bc_province(bl[:, 0], bl[:, 1])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.22})
    for a, la, lo, yy, title, ms in ((ax[0], lat[ok], lon[ok], y[ok], "(a) State domains (0.25 degree)", 3.2),
                                    (ax[1], bl[off, 0], bl[off, 1], yb[off], "(b) British Columbia (0.5 degree)", 9)):
        a.scatter(lo[yy == 0], la[yy == 0], s=ms, marker="s", color=GRID, linewidths=0, label="Other covered cell")
        a.scatter(lo[yy == 1], la[yy == 1], s=ms, marker="s", color=BLUE, linewidths=0, label="Positive cell (gold record near center)")
        a.set_title(title, fontsize=9, loc="left", color=INK)
        a.set_xlabel("Longitude")
        a.set_aspect(1 / np.cos(np.deg2rad(la.mean())))
    ax[0].set_ylabel("Latitude")
    for s, (x, yv) in {"Nevada": (-116.8, 39.3), "Arizona": (-111.7, 34.3), "California": (-121.3, 37.0), "Utah": (-111.6, 39.4)}.items():
        ax[0].text(x, yv, s, ha="center", va="center", fontsize=8, color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2))
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, markerscale=1.6, handletextpad=0.3, bbox_to_anchor=(0.5, 0.93))
    save(fig, "fig1_domains")


def fig_main():
    a14 = json.load(open(RES / "paper9_a14_official_results.json"))
    a15 = json.load(open(RES / "paper9_a15_results.json"))
    rows = []
    for s in STATES + ["British_Columbia"]:
        m = a14[s]["mask_scaling"]
        g = a15[s]["diff"]["G-B1"] if s in a15 else None
        rows.append((s.replace("_", " "), m["diff"], m["joint"]["ci"], (g["point"], g["ci_joint"]) if g else None))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, (name, d, ci, g) in enumerate(rows):
        yy = len(rows) - 1 - i
        o = 0.14 if g else 0.0
        ax.plot(ci, [yy + o] * 2, color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(d, yy + o, "o", color=BLUE, ms=6, mec="white", mew=1, label="Occurrence model" if i == 0 else None)
        if g:
            ax.plot(g[1], [yy - 0.14] * 2, color=ORANGE, lw=2, solid_capstyle="round")
            ax.plot(g[0], yy - 0.14, "D", color=ORANGE, ms=5.5, mec="white", mew=1, label="Geology and geophysics model" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("Held-out AUC of the model minus AUC of the distance baseline")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig2_main_comparison")


def fig_radius():
    f = RES / "paper9_a18_states_results.json"
    if not f.exists():
        print("no A18 states file yet")
        return
    d = json.load(open(f))
    a14 = json.load(open(RES / "paper9_a14_official_results.json"))
    radii = [r for r in ("5.0", "7.5", "10.0", "15.0") if r in d and all(s in d[r] for s in STATES)]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for a, s in zip(ax, STATES):
        a.axhline(0, color=MUTED, lw=0.8)
        for key, col, mk, off, lab in (("M2-B1", BLUE, "o", -0.18, "Occurrence model"), ("G-B1", ORANGE, "D", 0.18, "Geology and geophysics model")):
            xs = [float(r) + off for r in radii]
            pt = [d[r][s]["diff"][key]["point"] for r in radii]
            a.plot(xs, pt, color=col, lw=1.2, alpha=0.6)
            for x, r in zip(xs, radii):
                j = d[r][s]["diff"][key]["joint"]
                ci = j["ci_first300"] if r == "5.0" else j["ci"]
                if r == "5.0" and key == "M2-B1":
                    ci = a14[s]["mask_scaling"]["joint"]["ci"]  # the interval printed in the main table
                a.plot([x, x], ci, color=col, lw=2, solid_capstyle="round")
            a.plot(xs, pt, mk, color=col, ms=5, mec="white", mew=0.9, label=lab)
        a.set_title(s, fontsize=9, loc="left", color=INK)
        a.set_xticks([5, 7.5, 10, 15])
        a.set_xticklabels(["5", "7.5", "10", "15"], fontsize=7.5)
        a.grid(axis="y", color=GRID, lw=0.5)
        a.set_axisbelow(True)
    ax[0].set_ylabel("Model AUC minus\nbaseline AUC")
    fig.supxlabel("Label radius (km)", fontsize=9, y=-0.1)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 1.38), ncol=2)
    save(fig, "fig3_label_radius")


which = sys.argv[2:] or ["map", "main", "radius"]
if "main" in which:
    fig_main()
if "radius" in which:
    fig_radius()
if "map" in which:
    fig_map()
