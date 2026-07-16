"""Spatial audit for an MRDS-descriptor-defined epithermal Au subset.

This is not a replacement for a curated deposit-model database.  It tests
whether the non-target mineral-context representation can rank grid cells near
Nevada Au records carrying explicit epithermal descriptors, without using
gold-occurrence distance or mine/prospect proximity as predictors.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np


# Resolve the repository root so the audit runs after a normal clone.
PROJECT = Path(__file__).resolve().parents[1]
GRID_PATH = PROJECT / "data" / "processed" / "nevada_gold_pu_grid_nonleaky_real_layers.csv"
POINT_PATH = PROJECT / "data" / "processed" / "mrds_gold_nevada_positive_points.csv"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"

EPITHERMAL_TERMS = (
    "epithermal", "comstock", "hot spring", "hot-spring", "low-sulfid",
    "high-sulfid", "quartz-alunite",
)
PATHFINDER_PREFIXES = ("nearest_AG_", "nearest_AS_", "nearest_SB_", "nearest_HG_", "nearest_TE_", "nearest_BI_")
RADII_KM = (5.0, 25.0, 100.0)


def number(value, default=np.nan):
    try:
        text = str(value).strip().replace("<", "").replace(">", "").replace("=", "")
        return float(text) if text and text.lower() not in {"nan", "none", "null"} else default
    except (TypeError, ValueError):
        return default


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def haversine_km(lat_a, lon_a, lat_b, lon_b):
    lat_a, lon_a = np.radians(lat_a), np.radians(lon_a)
    lat_b, lon_b = np.radians(lat_b), np.radians(lon_b)
    dlat = lat_a[:, None] - lat_b[None, :]
    dlon = lon_a[:, None] - lon_b[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_a)[:, None] * np.cos(lat_b)[None, :] * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def auc(y, score):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    # Average ranks for tied scores.
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    for k in np.where(counts > 1)[0]:
        ids = np.where(inverse == k)[0]
        ranks[ids] = ranks[ids].mean()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_enrichment(y, score, fraction=0.10):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    k = max(1, int(round(len(y) * fraction)))
    top = np.argsort(score)[::-1][:k]
    overall = y.mean()
    return float(y[top].mean() / overall) if overall > 0 else float("nan")


def bootstrap_ci(y, score, metric, seed=20260716, repeats=600):
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    pos, unl = np.where(y == 1)[0], np.where(y == 0)[0]
    values = []
    for _ in range(repeats):
        ids = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(unl, len(unl), replace=True)])
        values.append(metric(y[ids], score[ids]))
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def make_features(rows, include_pathfinders):
    columns = list(rows[0])
    nongold = [name for name in columns if name.startswith("distance_to_nongold_")]
    blocks, names = [], []
    for name in nongold:
        distance = np.array([number(row.get(name), 9999.0) for row in rows], dtype=float)
        for radius in RADII_KM:
            blocks.append(np.exp(-distance / radius))
            names.append(f"{name}_kernel_{int(radius)}km")
        blocks.append(1.0 / (1.0 + distance))
        names.append(f"{name}_inverse_distance")
    if include_pathfinders:
        allowed = [name for name in columns if name.startswith(PATHFINDER_PREFIXES) and "AU_" not in name]
        for name in allowed:
            value = np.array([number(row.get(name)) for row in rows], dtype=float)
            value = np.sign(value) * np.log1p(np.abs(value))
            blocks.append(value)
            names.append(name)
    matrix = np.column_stack(blocks)
    keep = np.isfinite(matrix).any(axis=0)
    return matrix[:, keep], [name for name, include in zip(names, keep) if include], nongold


def fit_transform(train_x, test_x):
    median = np.nanmedian(train_x, axis=0)
    median[~np.isfinite(median)] = 0.0
    train = np.where(np.isfinite(train_x), train_x, median)
    test = np.where(np.isfinite(test_x), test_x, median)
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd < 1e-10] = 1.0
    return (train - mean) / sd, (test - mean) / sd


def train_logistic(x, y, epochs=450, learning_rate=0.05, l2=0.05):
    xb = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(xb.shape[1], dtype=float)
    regularize = np.ones_like(weights)
    regularize[0] = 0.0
    for _ in range(epochs):
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(xb @ weights, -35, 35)))
        gradient = xb.T @ (probabilities - y) / len(y) + l2 * regularize * weights
        weights -= learning_rate * gradient
    return weights


def predict(weights, x):
    xb = np.column_stack([np.ones(len(x)), x])
    return 1.0 / (1.0 + np.exp(-np.clip(xb @ weights, -35, 35)))


def quadrant(lat, lon):
    return ("north" if lat >= 38.55 else "south") + "_" + ("west" if lon < -117.0 else "east")


def cross_validated_scores(rows, x, y, seed=57):
    rng = np.random.default_rng(seed)
    groups = np.array([quadrant(number(r["latitude"]), number(r["longitude"])) for r in rows])
    scores = np.full(len(rows), np.nan)
    fold_rows = []
    for fold, held in enumerate(sorted(set(groups)), start=1):
        train_ids, test_ids = np.where(groups != held)[0], np.where(groups == held)[0]
        train_x, test_x = fit_transform(x[train_ids], x[test_ids])
        pos = train_ids[y[train_ids] == 1]
        unl = train_ids[y[train_ids] == 0]
        model_predictions = []
        for _ in range(20):
            sampled_unl = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
            fit_ids = np.concatenate([pos, sampled_unl])
            rng.shuffle(fit_ids)
            local = np.searchsorted(train_ids, fit_ids)
            weights = train_logistic(train_x[local], y[fit_ids])
            model_predictions.append(predict(weights, test_x))
        scores[test_ids] = np.mean(model_predictions, axis=0)
        fold_rows.append({
            "fold": fold,
            "heldout_quadrant": held,
            "test_cells": int(len(test_ids)),
            "test_positive_cells": int(y[test_ids].sum()),
            "auc": auc(y[test_ids], scores[test_ids]),
        })
    return scores, fold_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(rows, path):
    from reportlab.lib.colors import HexColor
    from reportlab.pdfgen import canvas

    page_w, page_h = 520, 310
    chart_x, chart_y, chart_w, chart_h = 68, 80, 410, 160
    canvas_out = canvas.Canvas(str(path), pagesize=(page_w, page_h))
    canvas_out.setTitle("Nevada epithermal-descriptor audit")
    canvas_out.setFont("Helvetica-Bold", 15)
    canvas_out.drawCentredString(page_w / 2, 275, "Nevada epithermal-descriptor audit")
    canvas_out.setFont("Helvetica", 8.5)
    canvas_out.drawCentredString(page_w / 2, 258, "MRDS text descriptors; no gold-distance or mine-proximity predictor")
    canvas_out.setStrokeColor(HexColor("#444444"))
    canvas_out.line(chart_x, chart_y, chart_x, chart_y + chart_h)
    canvas_out.line(chart_x, chart_y, chart_x + chart_w, chart_y)
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = chart_y + (tick - 0.45) / 0.55 * chart_h
        canvas_out.setStrokeColor(HexColor("#dddddd"))
        canvas_out.line(chart_x, y, chart_x + chart_w, y)
        canvas_out.setFillColor(HexColor("#333333"))
        canvas_out.drawRightString(chart_x - 7, y - 3, f"{tick:.1f}")
    colors = ("#8c6d31", "#1b9e77", "#7570b3")
    labels = ("Nearest context", "NGETF context", "NGETF + pathfinders")
    bar_w = 75
    for i, (row, color, label) in enumerate(zip(rows, colors, labels)):
        value = float(row["spatial_auc"])
        low, high = float(row["auc_ci_low"]), float(row["auc_ci_high"])
        x = chart_x + 45 + i * 130
        bar_h = (value - 0.45) / 0.55 * chart_h
        canvas_out.setFillColor(HexColor(color))
        canvas_out.rect(x, chart_y, bar_w, max(0, bar_h), fill=1, stroke=0)
        y_low = chart_y + (low - 0.45) / 0.55 * chart_h
        y_high = chart_y + (high - 0.45) / 0.55 * chart_h
        canvas_out.setStrokeColor(HexColor("#222222"))
        canvas_out.line(x + bar_w / 2, y_low, x + bar_w / 2, y_high)
        canvas_out.line(x + bar_w / 2 - 4, y_low, x + bar_w / 2 + 4, y_low)
        canvas_out.line(x + bar_w / 2 - 4, y_high, x + bar_w / 2 + 4, y_high)
        canvas_out.setFillColor(HexColor("#222222"))
        canvas_out.setFont("Helvetica-Bold", 9)
        canvas_out.drawCentredString(x + bar_w / 2, chart_y + bar_h + 7, f"{value:.3f}")
        canvas_out.setFont("Helvetica", 8)
        canvas_out.drawCentredString(x + bar_w / 2, chart_y - 15, label)
    canvas_out.setFont("Helvetica", 8)
    canvas_out.drawString(13, 20, "AUC; 95% stratified bootstrap intervals. Descriptor proxy, not a curated deposit-model inventory.")
    canvas_out.save()


def main():
    for folder in (RESULTS, FIGURES, NOTES):
        folder.mkdir(parents=True, exist_ok=True)
    rows = read_csv(GRID_PATH)
    points = read_csv(POINT_PATH)
    fields = ("dep_type", "model", "alteration", "ore_ctrl", "structure", "hrock_type", "arock_type")
    selected = []
    for point in points:
        if point.get("state") != "Nevada":
            continue
        text = " ".join(point.get(field, "") or "" for field in fields).lower()
        if any(term in text for term in EPITHERMAL_TERMS):
            selected.append(point)
    grid_lat = np.array([number(row["latitude"]) for row in rows])
    grid_lon = np.array([number(row["longitude"]) for row in rows])
    point_lat = np.array([number(row["latitude"]) for row in selected])
    point_lon = np.array([number(row["longitude"]) for row in selected])
    min_distance = haversine_km(grid_lat, grid_lon, point_lat, point_lon).min(axis=1)
    labels = (min_distance <= 5.0).astype(int)

    context_x, context_names, nongold = make_features(rows, include_pathfinders=False)
    pathfinder_x, pathfinder_names, _ = make_features(rows, include_pathfinders=True)
    baseline_distance = np.min(np.column_stack([[number(r.get(name), 9999.0) for r in rows] for name in nongold]), axis=1)
    baseline_score = -baseline_distance
    context_score, context_folds = cross_validated_scores(rows, context_x, labels)
    pathfinder_score, pathfinder_folds = cross_validated_scores(rows, pathfinder_x, labels)

    models = [
        ("nearest_non_gold_context", baseline_score, 1, []),
        ("ngetf_context_only", context_score, len(context_names), context_folds),
        ("ngetf_with_pathfinders", pathfinder_score, len(pathfinder_names), pathfinder_folds),
    ]
    summary = []
    for name, score, features, folds in models:
        ci_auc = bootstrap_ci(labels, score, auc, seed=20260716 + len(name))
        ci_enrichment = bootstrap_ci(labels, score, top_enrichment, seed=20260717 + len(name))
        summary.append({
            "model": name,
            "spatial_auc": round(auc(labels, score), 4),
            "auc_ci_low": round(ci_auc[0], 4),
            "auc_ci_high": round(ci_auc[1], 4),
            "top10_enrichment": round(top_enrichment(labels, score), 3),
            "top10_enrichment_ci_low": round(ci_enrichment[0], 3),
            "top10_enrichment_ci_high": round(ci_enrichment[1], 3),
            "features": features,
            "quadrant_fold_aucs": "; ".join("%.3f" % row["auc"] for row in folds) if folds else "not fitted",
        })
    write_csv(RESULTS / "paper9_epithermal_descriptor_audit.csv", summary)
    metadata = {
        "scope": "MRDS-descriptor-defined epithermal Au occurrence audit, not a curated deposit-model database",
        "source_state": "Nevada",
        "descriptor_terms": list(EPITHERMAL_TERMS),
        "descriptor_records": len(selected),
        "grid_cells": len(rows),
        "positive_grid_cells_within_5km": int(labels.sum()),
        "heldout_protocol": "four quadrant spatial holdouts; NGETF uses 20 positive-unlabeled resamples per holdout",
        "excluded_predictors": ["distance_to_nearest_gold_km", "known_gold_positive", "distance_to_usmin_mine_feature_km", "all target gold occurrence records"],
        "fold_details": {"context_only": context_folds, "with_pathfinders": pathfinder_folds},
    }
    (RESULTS / "paper9_epithermal_descriptor_audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (NOTES / "epithermal_descriptor_audit.md").write_text(
        "# Nevada epithermal-descriptor audit\n\n"
        "This audit selects Nevada MRDS Au records with explicit epithermal-related language in deposit, model, alteration, ore-control, structure, or host-rock fields. "
        "It is a reproducible descriptor proxy, not a geologist-curated deposit inventory. Grid cells within 5 km of the selected records are treated as positives. "
        "The predictors exclude gold-distance, gold labels, and mine/prospect proximity. Results use four spatial quadrant holdouts and positive-unlabeled resampling. "
        "A company should use this only after applying a local deposit-model screen and must not interpret it as a drilling or reserve forecast.\n",
        encoding="utf-8",
    )
    make_figure(summary, FIGURES / "paper9_epithermal_descriptor_audit.pdf")
    print(json.dumps(metadata, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
