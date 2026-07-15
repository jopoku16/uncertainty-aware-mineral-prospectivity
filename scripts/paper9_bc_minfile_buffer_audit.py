"""Strict spatial-buffer audit for the independent British Columbia test.

Gold-labelled MINFILE records never enter the predictor features.  This audit
goes further: before scoring British Columbia, it removes every non-gold
MINFILE context record within a specified distance of any gold evaluation
record.  It therefore tests whether the external ranking persists after
discarding nearby auxiliary-mineral evidence.
"""

import csv
import json

import numpy as np

from paper9_bc_minfile_external_validation import (
    BC,
    RESULTS,
    WEST,
    auc,
    bootstrap_auc,
    feature_map,
    haversine,
    make_grid,
    read_bc_minfile,
    read_western_mrds,
    run_model,
    top_enrichment,
)


def remove_near_gold(context, gold, buffer_km):
    """Remove non-gold context points within buffer_km of BC gold labels."""
    filtered, summary = {}, {}
    for group, points in context.items():
        if not points:
            filtered[group] = []
            summary[group] = {"before": 0, "removed": 0, "after": 0}
            continue
        lat = np.array([point[0] for point in points], dtype=float)
        lon = np.array([point[1] for point in points], dtype=float)
        keep = haversine(lat, lon, gold) > buffer_km
        filtered[group] = [point for point, keep_point in zip(points, keep) if keep_point]
        summary[group] = {
            "before": int(len(points)),
            "removed": int((~keep).sum()),
            "after": int(keep.sum()),
        }
    return filtered, summary


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, minfile_total = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", WEST, west_gold, west_context)
    results = []

    for buffer_km in (25.0, 50.0):
        filtered_context, filtering = remove_near_gold(bc_context, bc_gold, buffer_km)
        bc_rows = make_grid("British_Columbia_MINFILE", BC, bc_gold, filtered_context)
        rows = west_rows + bc_rows
        x, _ = feature_map(rows, west_rows)
        y = np.array([int(row["known_gold_positive"]) for row in rows])
        train_idx = np.arange(len(west_rows))
        test_idx = np.arange(len(west_rows), len(rows))
        for mode, label in [
            ("ngetf", "NGETF multi-scale PU logistic"),
            ("maxent", "MaxEnt-style presence-background logistic"),
        ]:
            score = run_model(x, y, train_idx, test_idx, mode, seed=20260713 + int(buffer_km))
            test_y = y[test_idx]
            enrichment, hits, top_cells = top_enrichment(test_y, score)
            ci = bootstrap_auc(test_y, score, seed=20260800 + int(buffer_km))
            results.append({
                "context_exclusion_buffer_km": buffer_km,
                "method": label,
                "test_cells": int(len(test_y)),
                "test_positive_cells": int(test_y.sum()),
                "auc": auc(test_y, score),
                "auc_ci_95_low": ci[0],
                "auc_ci_95_high": ci[1],
                "top10_cells": top_cells,
                "top10_gold_positive_cells": hits,
                "top10_enrichment": enrichment,
                "nongold_context_records_removed": int(sum(item["removed"] for item in filtering.values())),
                "nongold_context_records_remaining": int(sum(item["after"] for item in filtering.values())),
            })

    csv_path = RESULTS / "paper9_bc_minfile_spatial_buffer_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        "purpose": "Independent-province spatial-buffer leakage audit.",
        "minfile_features_downloaded": minfile_total,
        "gold_labels": "BC MINFILE records with commodity code AU",
        "feature_policy": (
            "All AU-labelled records are excluded from context features. "
            "For each buffer, non-gold context records within the stated "
            "distance of any BC gold label are also excluded."
        ),
        "results": results,
    }
    (RESULTS / "paper9_bc_minfile_spatial_buffer_audit.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
