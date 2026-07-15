"""Add a MaxEnt-style baseline to the existing exact-GIS benchmark table."""

import csv
import importlib.util
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "paper9_exact_gis_baseline_benchmark.py"
spec = importlib.util.spec_from_file_location("paper9_exact", SCRIPT)
paper9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper9)


def main():
    grid = paper9.read_csv(
        PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
    )
    x, _ = paper9.feature_matrix(grid, include_full=True)
    y = np.array([int(row["known_gold_positive"]) for row in grid])
    results = []
    for test_state in paper9.STATES:
        train = np.array([i for i, row in enumerate(grid) if row["state"] != test_state])
        test = np.array([i for i, row in enumerate(grid) if row["state"] == test_state])
        ensemble = np.vstack([
            paper9.baseline_scores(x, y, train, test, "maxent_style", 810 + draw)
            for draw in range(5)
        ])
        score = ensemble.mean(axis=0)
        labels = y[test]
        top = paper9.top_metrics(labels, score)
        auc_ci = paper9.bootstrap_metric_ci(labels, score, "auc", seed=4200 + len(results))
        enrichment_ci = paper9.bootstrap_metric_ci(
            labels, score, "enrichment", seed=5200 + len(results)
        )
        results.append({
            "method": "maxent_style",
            "test_state": test_state,
            "test_cells": int(len(test)),
            "test_positive_cells": int(labels.sum()),
            "auc": paper9.auc(labels, score),
            "auc_ci_95_low": auc_ci[0],
            "auc_ci_95_high": auc_ci[1],
            "top10_known_positive_rate": top["known_positive_rate"],
            "top10_enrichment": top["enrichment"],
            "top10_enrichment_ci_95_low": enrichment_ci[0],
            "top10_enrichment_ci_95_high": enrichment_ci[1],
        })

    result_path = PROJECT / "results" / "paper9_established_baseline_comparison.csv"
    existing = paper9.read_csv(result_path)
    combined = [row for row in existing if row["method"] != "maxent_style"] + results
    fieldnames = list(results[0])
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)
    paper9.write_csv(
        PROJECT / "results" / "paper9_maxent_style_baseline_comparison.csv", results
    )
    print(results)


if __name__ == "__main__":
    main()
