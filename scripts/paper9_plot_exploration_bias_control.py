"""Figure for the exploration-intensity control test."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "results" / "paper9_exploration_bias_control.csv"
OUTS = [PROJECT / "figures" / "paper9_exploration_bias_control.pdf",
        PROJECT / "submission" / "NRR_2026_08" / "02_source" / "figures" / "paper9_exploration_bias_control.pdf",
        PROJECT / "submission" / "NRR_2026_08" / "03_figures" / "paper9_exploration_bias_control.pdf"]

LABEL = {
    "M0_coordinates": "Coordinates only\n(2 features)",
    "M1_effort_proxy": "Nearest non-gold record\n(1 distance, 6 features)",
    "M2_ngetf": "NGETF transfer field\n(60 features)",
    "M3_full": "Full published model\n(164 features)",
}
ORDER = ["M0_coordinates", "M1_effort_proxy", "M2_ngetf", "M3_full"]
COLORS = ["#b0b0b0", "#d1495b", "#2e86ab", "#1b3a4b"]

rows = list(csv.DictReader(SRC.open(encoding="utf-8")))
states = []
for r in rows:
    if r["test_state"] not in states:
        states.append(r["test_state"])

fig, ax = plt.subplots(figsize=(9.2, 4.6))
w = 0.2
xs = np.arange(len(states))

for i, model in enumerate(ORDER):
    vals, los, his = [], [], []
    for s in states:
        rec = next(r for r in rows if r["model"] == model and r["test_state"] == s)
        v = float(rec["auc"])
        vals.append(v)
        los.append(v - float(rec["auc_ci_95_low"]))
        his.append(float(rec["auc_ci_95_high"]) - v)
    ax.bar(xs + (i - 1.5) * w, vals, w, label=LABEL[model], color=COLORS[i],
           yerr=[los, his], capsize=2.5, error_kw={"lw": 0.9})

ax.axhline(0.5, color="black", lw=0.9, ls="--")
ax.text(len(states) - 0.45, 0.512, "chance", fontsize=8, ha="right")
ax.set_xticks(xs)
ax.set_xticklabels(states)
ax.set_ylabel("Held-out AUC")
ax.set_ylim(0.35, 1.0)
ax.set_title("Does the model learn geology, or where people have already looked?", fontsize=11)
ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

for out in OUTS:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(out)
