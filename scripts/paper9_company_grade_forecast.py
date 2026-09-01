import csv
import json
import math
from pathlib import Path

import numpy as np


PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
DATA = PROJECT / "data" / "processed" / "nevada_gold_pu_grid_nonleaky_real_layers.csv"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"

RADII_KM = [5, 10, 25, 50, 100]


def parse_float(value, default=None):
    try:
        if value is None:
            return default
        text = str(value).strip().replace("<", "").replace(">", "").replace("=", "")
        if not text or text.lower() in {"nan", "none", "null"}:
            return default
        return float(text)
    except ValueError:
        return default


def auc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores)
    ranked = labels[order]
    n_pos = int(ranked.sum())
    n_neg = int(len(ranked) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = np.arange(1, len(ranked) + 1)
    rank_sum = ranks[ranked == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def percentile_ranks(values, reverse=False):
    vals = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    out = np.full(len(vals), 0.5, dtype=float)
    mask = np.isfinite(vals)
    if not mask.any():
        return out
    idx = np.where(mask)[0]
    order = np.argsort(vals[idx])
    if reverse:
        order = order[::-1]
    ranks = np.empty(len(idx), dtype=float)
    ranks[order] = (np.arange(1, len(idx) + 1) / len(idx))
    out[idx] = ranks
    return out


def load_rows():
    with DATA.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["latitude"] = parse_float(row["latitude"])
        row["longitude"] = parse_float(row["longitude"])
        row["known_gold_positive"] = int(row["known_gold_positive"])
    return rows


def feature_columns(rows):
    cols = list(rows[0].keys())
    nongold = [c for c in cols if c.startswith("distance_to_nongold_")]
    geochem = [
        c for c in cols
        if c.startswith("nearest_") and sum(parse_float(r.get(c)) is not None for r in rows) >= 50
    ]
    return {
        "nongold": nongold,
        "geochem": geochem,
        "usmin": ["distance_to_usmin_mine_feature_km"],
        "support": ["distance_to_nearest_geochem_sample_km"],
    }


def transfer_matrix(rows, use_geochem=False, use_usmin=False, use_support=False):
    cols = feature_columns(rows)
    parts = []
    names = []
    n = len(rows)

    for col in cols["nongold"]:
        dist = np.array([parse_float(r.get(col), 9999.0) for r in rows], dtype=float)
        for radius in RADII_KM:
            parts.append(np.exp(-dist / radius).reshape(n, 1))
            names.append(f"{col}_kernel_{radius}km")
        parts.append((1.0 / (1.0 + dist)).reshape(n, 1))
        names.append(f"{col}_inverse_distance")

    if use_geochem:
        for col in cols["geochem"]:
            vals = []
            for r in rows:
                v = parse_float(r.get(col))
                vals.append(math.copysign(math.log1p(abs(v)), v) if v is not None else None)
            parts.append(percentile_ranks(vals).reshape(n, 1))
            names.append(col)

    if use_usmin:
        for col in cols["usmin"]:
            dist = [parse_float(r.get(col), 9999.0) for r in rows]
            parts.append(percentile_ranks(dist, reverse=True).reshape(n, 1))
            names.append(col)

    if use_support:
        for col in cols["support"]:
            dist = [parse_float(r.get(col), 9999.0) for r in rows]
            parts.append(percentile_ranks(dist, reverse=True).reshape(n, 1))
            names.append(col)

    x = np.hstack(parts).astype(float)
    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    x = (x - mean) / sd
    return x, names


def train_logistic(x, y, epochs=220, lr=0.08, l2=0.03):
    y = np.asarray(y, dtype=float)
    xb = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(xb.shape[1], dtype=float)
    reg = np.ones_like(w)
    reg[0] = 0.0
    for _ in range(epochs):
        z = np.clip(xb @ w, -35, 35)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (xb.T @ (p - y)) / len(y) + l2 * reg * w
        w -= lr * grad
    return w


def predict(w, x):
    xb = np.column_stack([np.ones(len(x)), x])
    z = np.clip(xb @ w, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def fit_pu(rows, x, n_models=8, seed=77):
    rng = np.random.default_rng(seed)
    labels = np.array([r["known_gold_positive"] for r in rows], dtype=int)
    pos = np.where(labels == 1)[0]
    unl = np.where(labels == 0)[0]
    preds = []
    for _ in range(n_models):
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        train_idx = np.concatenate([pos, neg])
        rng.shuffle(train_idx)
        y = labels[train_idx]
        w = train_logistic(x[train_idx], y)
        preds.append(predict(w, x))
    stack = np.vstack(preds)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


def spatial_group(row, scheme):
    if scheme == "quadrant":
        ew = "W" if row["longitude"] < -117.0 else "E"
        ns = "S" if row["latitude"] < 38.55 else "N"
        return ns + ew
    return f"{math.floor(row['latitude'])}_{math.floor(row['longitude'])}"


def spatial_holdout(rows, x, scheme="quadrant", seed=19):
    rng = np.random.default_rng(seed)
    labels = np.array([r["known_gold_positive"] for r in rows], dtype=int)
    blocks = sorted(set(spatial_group(r, scheme) for r in rows))
    if scheme == "quadrant":
        folds = [[b] for b in blocks]
    else:
        rng.shuffle(blocks)
        folds = [[] for _ in range(4)]
        for i, block in enumerate(blocks):
            folds[i % 4].append(block)

    all_y, all_s, fold_out = [], [], []
    for k, held_blocks in enumerate(folds, 1):
        held = set(held_blocks)
        train = np.array([i for i, r in enumerate(rows) if spatial_group(r, scheme) not in held])
        test = np.array([i for i, r in enumerate(rows) if spatial_group(r, scheme) in held])
        pos = train[labels[train] == 1]
        unl = train[labels[train] == 0]
        if len(pos) == 0 or len(unl) == 0 or len(test) == 0:
            continue
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        w = train_logistic(x[fit], labels[fit], epochs=180)
        scores = predict(w, x[test])
        ys = labels[test]
        fold_auc = auc(ys, scores)
        fold_out.append({
            "fold": k,
            "heldout": held_blocks,
            "test_cells": int(len(test)),
            "test_positives": int(ys.sum()),
            "auc": fold_auc,
        })
        all_y.extend(ys.tolist())
        all_s.extend(scores.tolist())
    return {"folds": fold_out, "pooled_auc": auc(all_y, all_s)}


def top_metrics(rows, scores, fraction):
    labels = np.array([r["known_gold_positive"] for r in rows], dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores)[::-1]
    k = max(1, round(len(rows) * fraction))
    top = order[:k]
    total_pos = int(labels.sum())
    top_pos = int(labels[top].sum())
    overall = total_pos / len(rows)
    rate = top_pos / k
    return {
        "fraction": fraction,
        "cells": int(k),
        "known_positive_cells": top_pos,
        "positive_rate": float(rate),
        "overall_positive_rate": float(overall),
        "enrichment": float(rate / overall) if overall else None,
        "recall": float(top_pos / total_pos) if total_pos else None,
    }


def decision(p, u, p90, p25, u75):
    if p >= p90 and u <= u75:
        return "drill_ready_review"
    if p >= p90 and u > u75:
        return "sample_next"
    if p <= p25 and u <= u75:
        return "low_priority"
    return "geologist_review"


def write_company_map(rows, out_path):
    colors = {
        "drill_ready_review": "#9e0142",
        "sample_next": "#f46d43",
        "geologist_review": "#74add1",
        "low_priority": "#313695",
    }
    width, height, pad = 980, 900, 70
    min_lat, max_lat = min(r["latitude"] for r in rows), max(r["latitude"] for r in rows)
    min_lon, max_lon = min(r["longitude"] for r in rows), max(r["longitude"] for r in rows)

    def sx(lon):
        return pad + (lon - min_lon) / (max_lon - min_lon) * (width - 2 * pad)

    def sy(lat):
        return height - pad - (lat - min_lat) / (max_lat - min_lat) * (height - 2 * pad)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="490" y="34" text-anchor="middle" font-family="Arial" font-size="21" font-weight="700">Company-Grade Gold Prospectivity Forecast: NGETF-Conservative</text>',
        f'<rect x="{pad}" y="{pad}" width="{width-2*pad}" height="{height-2*pad}" fill="#f7f7f7" stroke="#222"/>',
    ]
    for r in rows:
        radius = 2.5 + 6.0 * r["company_probability"]
        opacity = 0.30 + 0.60 * r["field_confidence"]
        parts.append(
            f'<circle cx="{sx(r["longitude"]):.1f}" cy="{sy(r["latitude"]):.1f}" r="{radius:.2f}" fill="{colors[r["field_action"]]}" fill-opacity="{opacity:.2f}"/>'
        )
    lx, ly = pad, height - 38
    for key, label in [
        ("drill_ready_review", "Drill-ready review"),
        ("sample_next", "Sample next"),
        ("geologist_review", "Geologist review"),
        ("low_priority", "Low priority"),
    ]:
        parts.append(f'<circle cx="{lx}" cy="{ly}" r="8" fill="{colors[key]}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly+5}" font-family="Arial" font-size="13">{label}</text>')
        lx += 205
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    for path in [RESULTS, FIGURES, NOTES]:
        path.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    labels = np.array([r["known_gold_positive"] for r in rows], dtype=int)
    configs = {
        "ngetf_conservative": dict(use_geochem=False, use_usmin=False, use_support=False),
        "ngetf_geochem_support": dict(use_geochem=True, use_usmin=False, use_support=True),
        "ngetf_full_company": dict(use_geochem=True, use_usmin=True, use_support=True),
    }

    comparison = []
    predictions = {}
    uncertainties = {}
    for name, cfg in configs.items():
        x, feats = transfer_matrix(rows, **cfg)
        pred, unc = fit_pu(rows, x)
        predictions[name] = pred
        uncertainties[name] = unc
        comparison.append({
            "model": name,
            "features": len(feats),
            "full_auc": auc(labels, pred),
            "quadrant_auc": spatial_holdout(rows, x, "quadrant")["pooled_auc"],
            "degree_block_auc": spatial_holdout(rows, x, "degree")["pooled_auc"],
            "top5_enrichment": top_metrics(rows, pred, 0.05)["enrichment"],
            "top10_enrichment": top_metrics(rows, pred, 0.10)["enrichment"],
            "top10_positive_rate": top_metrics(rows, pred, 0.10)["positive_rate"],
        })

    conservative = predictions["ngetf_conservative"]
    full = predictions["ngetf_full_company"]
    company_probability = 0.65 * conservative + 0.35 * full
    model_disagreement = np.abs(conservative - full)
    ensemble_uncertainty = np.maximum.reduce([
        uncertainties["ngetf_conservative"],
        uncertainties["ngetf_full_company"],
        model_disagreement,
    ])

    p90 = float(np.quantile(company_probability, 0.90))
    p25 = float(np.quantile(company_probability, 0.25))
    u75 = float(np.quantile(ensemble_uncertainty, 0.75))
    u95 = float(np.quantile(ensemble_uncertainty, 0.95))

    forecast_rows = []
    for row, p, u in zip(rows, company_probability, ensemble_uncertainty):
        conf = max(0.0, 1.0 - min(float(u), u95) / u95) if u95 > 0 else 1.0
        forecast_rows.append({
            "grid_id": row["grid_id"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "company_probability": round(float(p), 6),
            "model_uncertainty": round(float(u), 6),
            "field_confidence": round(float(conf), 6),
            "field_action": decision(float(p), float(u), p90, p25, u75),
            "known_gold_positive": row["known_gold_positive"],
            "pu_status": row["pu_status"],
        })
    forecast_rows.sort(key=lambda r: r["company_probability"], reverse=True)

    forecast_path = RESULTS / "paper9_company_grade_gold_forecast.csv"
    top100_path = RESULTS / "paper9_top100_field_targets.csv"
    comparison_path = RESULTS / "paper9_company_model_comparison.csv"
    metrics_path = RESULTS / "paper9_company_grade_forecast_metrics.json"
    map_path = FIGURES / "paper9_company_grade_gold_forecast_map.svg"
    note_path = NOTES / "company_grade_forecast_package.md"

    write_csv(forecast_path, forecast_rows)
    top100 = []
    for rank, row in enumerate(forecast_rows[:100], 1):
        item = {"rank": rank}
        item.update(row)
        top100.append(item)
    write_csv(top100_path, top100)
    write_csv(comparison_path, comparison)
    write_company_map(forecast_rows, map_path)

    zone_counts = {}
    zone_rates = {}
    for action in sorted(set(r["field_action"] for r in forecast_rows)):
        subset = [r for r in forecast_rows if r["field_action"] == action]
        zone_counts[action] = len(subset)
        zone_rates[action] = sum(r["known_gold_positive"] for r in subset) / len(subset) if subset else None

    metrics = {
        "purpose": "Company-grade field-priority gold prospectivity forecast",
        "model": "NGETF-Conservative ensemble",
        "warning": "This is decision support for exploration prioritization, not proof of gold presence.",
        "comparison": comparison,
        "company_forecast_auc": auc(labels, company_probability),
        "top5": top_metrics(rows, company_probability, 0.05),
        "top10": top_metrics(rows, company_probability, 0.10),
        "top20": top_metrics(rows, company_probability, 0.20),
        "thresholds": {"p90": p90, "p25": p25, "u75": u75, "u95": u95},
        "field_action_counts": zone_counts,
        "field_action_known_positive_rates": zone_rates,
        "files": {
            "forecast": str(forecast_path),
            "top100_targets": str(top100_path),
            "comparison": str(comparison_path),
            "map": str(map_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    note = f"""# Company-Grade Gold Forecast Package

This package turns the NGETF model into a field-priority forecast that a geological team could use as decision support.

## What the model forecasts

The model estimates a prospectivity score for each Nevada grid cell. It does not claim that gold is present. It ranks land for follow-up review, sampling, mapping, or drilling consideration.

## Why this version is stronger

- It uses non-gold critical-mineral transfer fields, so the main signal is not a direct gold-location copy.
- It keeps a conservative model separate from the fuller company-style model.
- It reports spatial-block validation, top-zone enrichment, and field-action zones.
- It reports uncertainty from both ensemble variation and disagreement between conservative and full forecasts.
- It gives a top-100 target list that can be checked by geologists.

## Main metrics

```json
{json.dumps(metrics, indent=2)}
```

## Field-use warning

A company should use this as a screening layer. Before land acquisition, drilling, or public claims, geologists should check geology, structure, land status, assay data, remote sensing, field mapping, and regulatory constraints.
"""
    note_path.write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
