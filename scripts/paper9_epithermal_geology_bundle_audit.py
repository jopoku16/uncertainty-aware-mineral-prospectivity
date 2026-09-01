"""Geology-and-structure audit for the Nevada epithermal-descriptor proxy subset.

The feature bundle is selected from the epithermal mineral-system concept before
model fitting: volcanic setting, structural setting, alteration descriptors,
magnetic/gravity context, and non-target mineral-system context.  It is still a
public-data audit, not a substitute for a curated deposit-model map.
"""

import csv
import json
from pathlib import Path

import numpy as np

from paper9_epithermal_descriptor_audit import (
    EPITHERMAL_TERMS, FIGURES, NOTES, POINT_PATH, PROJECT, RESULTS, auc,
    bootstrap_ci, cross_validated_scores, haversine_km, make_figure, number,
    read_csv, top_enrichment, write_csv,
)


GRID_PATH = PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
DISTANCE_FEATURES = (
    "distance_to_nongold_all_critical_km", "distance_to_nongold_copper_km",
    "distance_to_nongold_tungsten_km", "distance_to_nongold_molybdenum_km",
    "distance_to_geo_fault_structure_km", "distance_to_geo_volcanic_km",
    "distance_to_geo_alteration_km", "distance_to_sgmc_mapped_volcanic_km",
    "distance_to_sgmc_mapped_fault_km",
)
DIRECT_FEATURES = (
    "sgmc_contains_mapped_volcanic", "sgmc_fault_density_25km",
    "sgmc_fault_density_50km", "sgmc_fault_intersection_density_25km",
    "sgmc_fault_intersection_density_50km", "usgs_magnetic_abs_nearest_nt",
    "usgs_magnetic_mean_25km_nt", "usgs_magnetic_sd_25km_nt",
    "usgs_magnetic_range_50km_nt", "usgs_gravity_abs_nearest",
    "usgs_gravity_mean_25km", "usgs_gravity_sd_25km", "usgs_gravity_range_50km",
)


def feature_matrix(rows, geology_bundle):
    fields = DISTANCE_FEATURES[:4] if not geology_bundle else DISTANCE_FEATURES
    blocks, names = [], []
    for field in fields:
        distance = np.array([number(row.get(field), 9999.0) for row in rows], dtype=float)
        for radius in (5.0, 25.0, 100.0):
            blocks.append(np.exp(-distance / radius))
            names.append(f"{field}_kernel_{int(radius)}km")
        blocks.append(1.0 / (1.0 + distance))
        names.append(f"{field}_inverse_distance")
    if geology_bundle:
        for field in DIRECT_FEATURES:
            value = np.array([number(row.get(field)) for row in rows], dtype=float)
            blocks.append(np.sign(value) * np.log1p(np.abs(value)))
            names.append(field)
    matrix = np.column_stack(blocks)
    keep = np.isfinite(matrix).any(axis=0)
    return matrix[:, keep], [name for name, include in zip(names, keep) if include]


def main():
    rows = [row for row in read_csv(GRID_PATH) if row.get("state") == "Nevada"]
    points = read_csv(POINT_PATH)
    text_fields = ("dep_type", "model", "alteration", "ore_ctrl", "structure", "hrock_type", "arock_type")
    selected = [
        point for point in points
        if point.get("state") == "Nevada"
        and any(term in " ".join(point.get(field, "") or "" for field in text_fields).lower() for term in EPITHERMAL_TERMS)
    ]
    grid_lat = np.array([number(row["latitude"]) for row in rows])
    grid_lon = np.array([number(row["longitude"]) for row in rows])
    point_lat = np.array([number(row["latitude"]) for row in selected])
    point_lon = np.array([number(row["longitude"]) for row in selected])
    labels = (haversine_km(grid_lat, grid_lon, point_lat, point_lon).min(axis=1) <= 5.0).astype(int)

    mineral_x, mineral_names = feature_matrix(rows, geology_bundle=False)
    geology_x, geology_names = feature_matrix(rows, geology_bundle=True)
    mineral_score, mineral_folds = cross_validated_scores(rows, mineral_x, labels, seed=101)
    geology_score, geology_folds = cross_validated_scores(rows, geology_x, labels, seed=101)
    summary = []
    for name, score, features, folds in (
        ("ngetf_mineral_context", mineral_score, len(mineral_names), mineral_folds),
        ("ngetf_epithermal_geology_bundle", geology_score, len(geology_names), geology_folds),
    ):
        auc_ci = bootstrap_ci(labels, score, auc, seed=20260720 + len(name))
        enr_ci = bootstrap_ci(labels, score, top_enrichment, seed=20260730 + len(name))
        summary.append({
            "model": name,
            "spatial_auc": round(auc(labels, score), 4),
            "auc_ci_low": round(auc_ci[0], 4),
            "auc_ci_high": round(auc_ci[1], 4),
            "top10_enrichment": round(top_enrichment(labels, score), 3),
            "top10_enrichment_ci_low": round(enr_ci[0], 3),
            "top10_enrichment_ci_high": round(enr_ci[1], 3),
            "features": features,
            "quadrant_fold_aucs": "; ".join(f"{row['auc']:.3f}" for row in folds),
        })
    write_csv(RESULTS / "paper9_epithermal_geology_bundle_audit.csv", summary)
    metadata = {
        "scope": "Nevada MRDS-descriptor-defined epithermal Au occurrence audit with pre-specified public geology and structure features",
        "descriptor_records": len(selected),
        "nevada_grid_cells": len(rows),
        "positive_cells_within_5km": int(labels.sum()),
        "protocol": "four quadrant spatial holdouts; 20 positive-unlabeled resamples per holdout",
        "geology_bundle": list(DISTANCE_FEATURES[4:]) + list(DIRECT_FEATURES),
        "excluded_predictors": ["distance_to_nearest_gold_km", "known_gold_positive", "USMIN proximity", "target gold records"],
        "fold_details": {"mineral_context": mineral_folds, "epithermal_geology_bundle": geology_folds},
    }
    (RESULTS / "paper9_epithermal_geology_bundle_audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (NOTES / "epithermal_geology_bundle_audit.md").write_text(
        "# Nevada epithermal geology-bundle audit\n\n"
        "This audit is a reproducible public-data stress test. It defines a proxy subset from MRDS records carrying explicit epithermal descriptors, then compares a non-target mineral-context model with a geology-and-structure bundle selected for epithermal systems. "
        "The bundle uses volcanic, fault/structure, alteration, magnetic, gravity, and non-target mineral-context variables. It excludes gold-occurrence distance, target labels, and mine/prospect proximity. "
        "The results cannot replace a geologist-curated deposit-model inventory, local structural interpretation, sampling, or drilling.\n",
        encoding="utf-8",
    )
    # Reuse the compact PDF chart routine; it adapts to two bars.
    make_figure(summary, FIGURES / "paper9_epithermal_geology_bundle_audit.pdf")
    print(json.dumps(metadata, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
