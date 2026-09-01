"""Control test: is NGETF learning geology, or exploration intensity?

The anticipated referee objection is that proximity to any recorded mineral
occurrence is a proxy for where people have surveyed, and surveyed ground is also
where gold is found. If that objection holds, a model given only the
"someone recorded something here" distance should perform about as well as the
full NGETF model.

Four nested feature sets are compared under the identical positive-unlabeled
bagging procedure, kernel construction, standardization, and leave-one-state-out
holdout used elsewhere in the paper. Only the feature set changes.

  M0 coordinates : latitude and longitude only. Pure spatial position.
  M1 effort      : distance to the nearest non-gold record of ANY critical
                   commodity. The exploration-intensity proxy.
  M2 ngetf       : the full non-gold transfer field, all commodity distances.
  M3 full        : the published model, adding geology and geophysics.

Reading the result: if M1 is close to M3, the objection stands and the paper
should say so. If M3 clearly exceeds M1, the transfer field carries information
that mere survey proximity does not.
"""

import csv
import json
from pathlib import Path

import numpy as np

from paper9_exact_gis_baseline_benchmark import (
    RADII_KM,
    STATES,
    auc,
    bootstrap_metric_ci,
    parse_float,
    predict,
    read_csv,
    top_metrics,
    train_logistic,
)

PROJECT = Path(__file__).resolve().parents[1]
GRID = PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
OUT_CSV = PROJECT / "results" / "paper9_exploration_bias_control.csv"
OUT_JSON = PROJECT / "results" / "paper9_exploration_bias_control.json"

EFFORT_COL = "distance_to_nongold_all_critical_km"


def kernels(rows, cols):
    """Same kernel expansion the published feature matrix uses."""
    n = len(rows)
    blocks, names = [], []
    for col in cols:
        d = np.array([parse_float(r.get(col), 9999.0) for r in rows], dtype=float)
        for radius in RADII_KM:
            blocks.append(np.exp(-d / radius).reshape(n, 1))
            names.append("%s_kernel_%dkm" % (col, radius))
        blocks.append((1.0 / (1.0 + d)).reshape(n, 1))
        names.append("%s_inverse" % col)
    return blocks, names


def scalars(rows, cols):
    n = len(rows)
    blocks, names = [], []
    for col in cols:
        blocks.append(np.array([parse_float(r.get(col), 0.0) for r in rows], dtype=float).reshape(n, 1))
        names.append(col)
    return blocks, names


def standardize(blocks):
    x = np.hstack(blocks)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def build(rows, which):
    header = rows[0]
    if which == "M0_coordinates":
        b, n = scalars(rows, ["latitude", "longitude"])
    elif which == "M1_effort_proxy":
        b, n = kernels(rows, [EFFORT_COL])
    elif which == "M2_ngetf":
        cols = [c for c in header if c.startswith("distance_to_nongold_")]
        b, n = kernels(rows, cols)
    elif which == "M3_full":
        cols = [c for c in header
                if c.startswith("distance_to_nongold_")
                or c.startswith("distance_to_geo_")
                or c.startswith("distance_to_sgmc_")]
        b, n = kernels(rows, cols)
        sb, sn = scalars(rows, [
            "usgs_magnetic_nearest_nt", "usgs_magnetic_abs_nearest_nt",
            "usgs_magnetic_mean_25km_nt", "usgs_magnetic_sd_25km_nt",
            "usgs_magnetic_range_50km_nt",
            "usgs_gravity_nearest", "usgs_gravity_abs_nearest",
            "usgs_gravity_mean_25km", "usgs_gravity_sd_25km", "usgs_gravity_range_50km",
            "sgmc_fault_density_25km", "sgmc_fault_density_50km",
            "sgmc_fault_intersection_density_25km", "sgmc_fault_intersection_density_50km",
        ] + [c for c in header if c.startswith("sgmc_contains_")])
        b, n = b + sb, n + sn
    else:
        raise ValueError(which)
    return standardize(b), n


def fit_pu_local(rows, x, train_states, seed=818):
    """Identical to the published fit_pu, restated so the feature matrix varies."""
    rng = np.random.default_rng(seed)
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["state"] in train_states])
    pos = train[y[train] == 1]
    unl = train[y[train] == 0]
    preds = []
    for _ in range(10):
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        preds.append(predict(train_logistic(x[fit], y[fit]), x))
    return np.vstack(preds).mean(axis=0)


def main():
    rows = read_csv(GRID)
    labels = [int(r["known_gold_positive"]) for r in rows]
    models = ["M0_coordinates", "M1_effort_proxy", "M2_ngetf", "M3_full"]

    out, summary = [], {}
    for name in models:
        x, feats = build(rows, name)
        aucs = []
        for k, state in enumerate(STATES):
            scores = fit_pu_local(rows, x, [s for s in STATES if s != state], seed=818)
            idx = [i for i, r in enumerate(rows) if r["state"] == state]
            y = [labels[i] for i in idx]
            s = scores[idx]
            a = auc(y, s)
            ci = bootstrap_metric_ci(y, s, "auc", seed=5200 + k)
            aucs.append(a)
            out.append({
                "model": name, "n_features": len(feats), "test_state": state,
                "test_cells": len(idx), "test_positive_cells": sum(y),
                "auc": round(a, 4),
                "auc_ci_95_low": round(ci[0], 4), "auc_ci_95_high": round(ci[1], 4),
                "top10_enrichment": round(top_metrics(y, s)["enrichment"], 4),
            })
        summary[name] = {"n_features": len(feats),
                         "mean_auc": round(float(np.mean(aucs)), 4),
                         "min_auc": round(float(np.min(aucs)), 4),
                         "max_auc": round(float(np.max(aucs)), 4)}
        print("%-16s features=%-5d mean AUC=%.4f  (per state: %s)"
              % (name, len(feats), np.mean(aucs), ", ".join("%.3f" % a for a in aucs)))

    gain = summary["M3_full"]["mean_auc"] - summary["M1_effort_proxy"]["mean_auc"]
    summary["interpretation"] = {
        "mean_auc_gain_full_over_effort_proxy": round(gain, 4),
        "effort_proxy_explains_most_of_signal": bool(gain < 0.05),
        "note": ("If the gain is small, proximity to any recorded occurrence accounts "
                 "for most of the discrimination and the exploration-intensity "
                 "objection stands. If it is large, the transfer field carries "
                 "information beyond survey proximity."),
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nmean AUC gain, full over effort proxy: %+.4f" % gain)
    print(OUT_CSV)
    print(OUT_JSON)


if __name__ == "__main__":
    main()
