"""Add the proposed NGETF-style PU logistic method to the standard-baseline table.

This script uses the existing public-data feature table while the exact SGMC
geometry run is completed separately. It does not alter any labels or splits.
"""
import csv
from pathlib import Path

from paper9_exact_gis_baseline_benchmark import (
    STATES,
    auc,
    bootstrap_metric_ci,
    feature_matrix,
    fit_pu,
    read_csv,
    top_metrics,
)

PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
GRID = PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
OUT = PROJECT / "results" / "paper9_ngetf_geographic_holdout.csv"


def main():
    rows = read_csv(GRID)
    x, _ = feature_matrix(rows, include_full=True)
    labels = [int(row["known_gold_positive"]) for row in rows]
    output = []
    for k, state in enumerate(STATES):
        pred, _ = fit_pu(rows, x, [s for s in STATES if s != state], seed=818)
        idx = [i for i, row in enumerate(rows) if row["state"] == state]
        y = [labels[i] for i in idx]
        scores = pred[idx]
        tm = top_metrics(y, scores)
        auc_ci = bootstrap_metric_ci(y, scores, "auc", seed=5200 + k)
        enrich_ci = bootstrap_metric_ci(y, scores, "enrichment", seed=6200 + k)
        output.append({
            "method": "NGETF_PU_logistic",
            "test_state": state,
            "test_cells": len(idx),
            "test_positive_cells": sum(y),
            "auc": auc(y, scores),
            "auc_ci_95_low": auc_ci[0],
            "auc_ci_95_high": auc_ci[1],
            "top10_known_positive_rate": tm["known_positive_rate"],
            "top10_enrichment": tm["enrichment"],
            "top10_enrichment_ci_95_low": enrich_ci[0],
            "top10_enrichment_ci_95_high": enrich_ci[1],
        })
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(OUT)


if __name__ == "__main__":
    main()
