"""Seed stability for the exploration-intensity control.

The control test draws negative samples at random inside the positive-unlabeled
bagging loop, so a single seed reports one realisation of a stochastic procedure.
This repeats the whole comparison across independent seeds and reports which
findings survive. Any ordering that does not hold under every seed should not be
stated as a result.
"""

import csv
import json
from pathlib import Path

import numpy as np

from paper9_exact_gis_baseline_benchmark import STATES, auc, read_csv
from paper9_exploration_bias_control import GRID, build, fit_pu_local

SEEDS = [818, 202, 4711, 9090, 31337]
MODELS = ["M0_coordinates", "M1_effort_proxy", "M2_ngetf", "M3_full"]

PROJECT = Path(__file__).resolve().parents[1]
OUT_CSV = PROJECT / "results" / "paper9_exploration_bias_control_seeds.csv"
OUT_JSON = PROJECT / "results" / "paper9_exploration_bias_control_seeds.json"


def main():
    rows = read_csv(GRID)
    labels = [int(r["known_gold_positive"]) for r in rows]
    idx_by_state = {s: [i for i, r in enumerate(rows) if r["state"] == s] for s in STATES}

    raw, summary = [], {}
    per = {m: {s: [] for s in STATES} for m in MODELS}

    for model in MODELS:
        x, feats = build(rows, model)
        for seed in SEEDS:
            for state in STATES:
                scores = fit_pu_local(rows, x, [s for s in STATES if s != state], seed=seed)
                idx = idx_by_state[state]
                a = auc([labels[i] for i in idx], scores[idx])
                per[model][state].append(a)
                raw.append({"model": model, "seed": seed, "test_state": state,
                            "auc": round(a, 4)})
        means = [float(np.mean(per[model][s])) for s in STATES]
        summary[model] = {
            "n_features": len(feats),
            "per_state_mean": {s: round(float(np.mean(per[model][s])), 4) for s in STATES},
            "per_state_sd": {s: round(float(np.std(per[model][s], ddof=1)), 4) for s in STATES},
            "mean_auc": round(float(np.mean(means)), 4),
        }
        print("%-16s mean AUC=%.4f  " % (model, np.mean(means)) +
              "  ".join("%s %.3f(sd %.3f)" % (s[:2], np.mean(per[model][s]),
                                              np.std(per[model][s], ddof=1)) for s in STATES))

    # the two claims the new section makes
    ca_wins = sum(1 for k in range(len(SEEDS))
                  if per["M1_effort_proxy"]["California"][k] > per["M3_full"]["California"][k])
    gains = [np.mean([per["M3_full"][s][k] for s in STATES]) -
             np.mean([per["M1_effort_proxy"][s][k] for s in STATES]) for k in range(len(SEEDS))]
    m2_beats_m3 = sum(1 for k in range(len(SEEDS))
                      if np.mean([per["M2_ngetf"][s][k] for s in STATES]) >
                         np.mean([per["M3_full"][s][k] for s in STATES]))

    summary["claim_stability"] = {
        "seeds": len(SEEDS),
        "california_effort_proxy_beats_full_in_seeds": ca_wins,
        "california_claim_survives_all_seeds": ca_wins == len(SEEDS),
        "mean_gain_full_over_effort_per_seed": [round(g, 4) for g in gains],
        "mean_gain_full_over_effort_mean": round(float(np.mean(gains)), 4),
        "gain_positive_in_all_seeds": all(g > 0 for g in gains),
        "ngetf_only_beats_full_in_seeds": m2_beats_m3,
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    cs = summary["claim_stability"]
    print("\nCalifornia reversal holds in %d of %d seeds" % (ca_wins, len(SEEDS)))
    print("full-over-proxy gain positive in all seeds: %s (mean %+.4f)"
          % (cs["gain_positive_in_all_seeds"], cs["mean_gain_full_over_effort_mean"]))
    print("NGETF-only beats full in %d of %d seeds" % (m2_beats_m3, len(SEEDS)))
    print(OUT_JSON)


if __name__ == "__main__":
    main()
