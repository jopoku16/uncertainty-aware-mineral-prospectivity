import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas


PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"

MAGNETIC_GZ = RAW / "usgs_magnetic_xyz.gz"
INPUT_GRID = PROCESSED / "western_us_gold_transfer_grid_geology_enhanced.csv"

STATES = ["Nevada", "Arizona", "California", "Utah"]
RADII_KM = [5, 10, 25, 50, 100]


def parse_float(value, default=None):
    try:
        if value is None:
            return default
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except ValueError:
        return default


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_magnetic_subset(rows, margin=1.0):
    min_lat = min(float(r["latitude"]) for r in rows) - margin
    max_lat = max(float(r["latitude"]) for r in rows) + margin
    min_lon = min(float(r["longitude"]) for r in rows) - margin
    max_lon = max(float(r["longitude"]) for r in rows) + margin
    pts = []
    with gzip.open(MAGNETIC_GZ, "rt", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            lon = parse_float(parts[0])
            lat = parse_float(parts[1])
            val = parse_float(parts[2])
            if lon is None or lat is None or val is None:
                continue
            if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                pts.append((lat, lon, val))
    return np.asarray(pts, dtype=float)


def haversine_chunk(target_lat, target_lon, src_lat, src_lon):
    dlat = src_lat[None, :] - target_lat[:, None]
    dlon = src_lon[None, :] - target_lon[:, None]
    h = np.sin(dlat / 2) ** 2 + np.cos(target_lat)[:, None] * np.cos(src_lat)[None, :] * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def add_magnetic_features(rows, points, chunk=3500):
    enhanced = [dict(r) for r in rows]
    glat = np.radians(np.array([float(r["latitude"]) for r in rows]))
    glon = np.radians(np.array([float(r["longitude"]) for r in rows]))
    nearest_dist = np.full(len(rows), 9999.0)
    nearest_val = np.full(len(rows), np.nan)
    sum25 = np.zeros(len(rows))
    sumsq25 = np.zeros(len(rows))
    count25 = np.zeros(len(rows))
    min50 = np.full(len(rows), np.inf)
    max50 = np.full(len(rows), -np.inf)
    count50 = np.zeros(len(rows))

    plat = np.radians(points[:, 0])
    plon = np.radians(points[:, 1])
    pval = points[:, 2]
    for start in range(0, len(points), chunk):
        end = min(start + chunk, len(points))
        dist = haversine_chunk(glat, glon, plat[start:end], plon[start:end])
        local_min_idx = np.argmin(dist, axis=1)
        local_min = dist[np.arange(len(rows)), local_min_idx]
        better = local_min < nearest_dist
        nearest_dist[better] = local_min[better]
        nearest_val[better] = pval[start:end][local_min_idx[better]]

        mask25 = dist <= 25.0
        if mask25.any():
            vals = pval[start:end][None, :]
            sum25 += (mask25 * vals).sum(axis=1)
            sumsq25 += (mask25 * (vals ** 2)).sum(axis=1)
            count25 += mask25.sum(axis=1)

        mask50 = dist <= 50.0
        if mask50.any():
            vals = np.where(mask50, pval[start:end][None, :], np.inf)
            min50 = np.minimum(min50, vals.min(axis=1))
            vals = np.where(mask50, pval[start:end][None, :], -np.inf)
            max50 = np.maximum(max50, vals.max(axis=1))
            count50 += mask50.sum(axis=1)

    mean25 = np.divide(sum25, count25, out=np.full(len(rows), np.nan), where=count25 > 0)
    var25 = np.divide(sumsq25, count25, out=np.full(len(rows), np.nan), where=count25 > 0) - mean25 ** 2
    sd25 = np.sqrt(np.maximum(var25, 0))
    range50 = np.where(count50 > 0, max50 - min50, np.nan)

    global_mean = float(np.nanmean(nearest_val))
    for arr in [nearest_val, mean25, sd25, range50]:
        arr[np.isnan(arr)] = global_mean if arr is not sd25 and arr is not range50 else 0.0

    for i, row in enumerate(enhanced):
        row["usgs_magnetic_nearest_nt"] = round(float(nearest_val[i]), 4)
        row["usgs_magnetic_abs_nearest_nt"] = round(float(abs(nearest_val[i])), 4)
        row["usgs_magnetic_mean_25km_nt"] = round(float(mean25[i]), 4)
        row["usgs_magnetic_sd_25km_nt"] = round(float(sd25[i]), 4)
        row["usgs_magnetic_range_50km_nt"] = round(float(range50[i]), 4)
        row["usgs_magnetic_nearest_distance_km"] = round(float(nearest_dist[i]), 4)
    return enhanced


def feature_matrix(rows, include_magnetic=False):
    dist_cols = [c for c in rows[0] if c.startswith("distance_to_nongold_") or c.startswith("distance_to_geo_")]
    blocks = []
    names = []
    n = len(rows)
    for col in dist_cols:
        dist = np.array([parse_float(r.get(col), 9999.0) for r in rows], dtype=float)
        for radius in RADII_KM:
            blocks.append(np.exp(-dist / radius).reshape(n, 1))
            names.append(f"{col}_kernel_{radius}km")
        blocks.append((1.0 / (1.0 + dist)).reshape(n, 1))
        names.append(f"{col}_inverse")
    if include_magnetic:
        for col in [
            "usgs_magnetic_nearest_nt",
            "usgs_magnetic_abs_nearest_nt",
            "usgs_magnetic_mean_25km_nt",
            "usgs_magnetic_sd_25km_nt",
            "usgs_magnetic_range_50km_nt",
        ]:
            blocks.append(np.array([parse_float(r.get(col), 0.0) for r in rows], dtype=float).reshape(n, 1))
            names.append(col)
    x = np.hstack(blocks)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, names


def train_logistic(x, y, epochs=300, lr=0.07, l2=0.05):
    xb = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(xb.shape[1])
    y = np.asarray(y, dtype=float)
    reg = np.ones_like(w)
    reg[0] = 0.0
    for _ in range(epochs):
        z = np.clip(xb @ w, -35, 35)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (xb.T @ (p - y)) / len(y) + l2 * reg * w
        w -= lr * grad
    return w


def predict(w, x):
    z = np.clip(np.column_stack([np.ones(len(x)), x]) @ w, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def fit_pu(rows, x, train_states, seed=404):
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
        w = train_logistic(x[fit], y[fit])
        preds.append(predict(w, x))
    stack = np.vstack(preds)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


def auc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.arange(1, len(scores) + 1)
    return float((ranks[labels[order] == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def top_metrics(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores)
    order = np.argsort(scores)[::-1]
    k = max(1, round(len(labels) * 0.10))
    top = order[:k]
    rate = float(labels[top].mean())
    overall = float(labels.mean())
    return {
        "known_positive_rate": rate,
        "overall_known_positive_rate": overall,
        "enrichment": float(rate / overall) if overall else None,
        "known_positive_count": int(labels[top].sum()),
    }


def run_transfer(rows, x, feature_set):
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    out = []
    for test_state in STATES:
        train_states = [s for s in STATES if s != test_state]
        pred, unc = fit_pu(rows, x, train_states)
        idx = [i for i, r in enumerate(rows) if r["state"] == test_state]
        labels = y[idx]
        scores = pred[idx]
        tm = top_metrics(labels, scores)
        out.append({
            "feature_set": feature_set,
            "test_state": test_state,
            "train_states": ", ".join(train_states),
            "test_cells": len(idx),
            "test_positive_cells": int(labels.sum()),
            "auc": auc(labels, scores),
            "top10_known_positive_rate": tm["known_positive_rate"],
            "test_overall_known_positive_rate": tm["overall_known_positive_rate"],
            "top10_enrichment": tm["enrichment"],
            "top10_known_positive_count": tm["known_positive_count"],
        })
    return out


def draw_chart(summary, out):
    rows = [r for r in summary if r["feature_set"] == "ngetf_plus_geology_plus_usgs_magnetic"]
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 42, "USGS Magnetic-Raster Transfer Test")
    y = h - 105
    x0, bw = 260, 350
    max_enrich = max(r["top10_enrichment"] for r in rows)
    for row in rows:
        c.setFont("Helvetica-Bold", 11)
        c.setFillColor(colors.black)
        c.drawRightString(x0 - 14, y + 7, row["test_state"])
        for j, (label, value, scale, color) in enumerate([
            ("AUC", row["auc"], 1.0, "#2166ac"),
            ("Top-10 enrichment", row["top10_enrichment"], max_enrich, "#b2182b"),
        ]):
            yy = y - j * 25
            c.setFillColor(colors.HexColor("#eeeeee"))
            c.rect(x0, yy, bw, 12, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(color))
            c.rect(x0, yy, bw * (value / scale), 12, fill=1, stroke=0)
            c.setFillColor(colors.black)
            c.setFont("Helvetica", 10)
            c.drawString(x0 + bw + 14, yy + 2, f"{label}: {value:.3f}" if label == "AUC" else f"{label}: {value:.2f}x")
        y -= 105
    c.showPage()
    c.save()


def main():
    rows = read_csv(INPUT_GRID)
    points = read_magnetic_subset(rows)
    enhanced = add_magnetic_features(rows, points)
    grid_path = PROCESSED / "western_us_gold_transfer_grid_geology_magnetic.csv"
    write_csv(grid_path, enhanced)
    x_geo, geo_names = feature_matrix(enhanced, include_magnetic=False)
    x_mag, mag_names = feature_matrix(enhanced, include_magnetic=True)
    summary = run_transfer(enhanced, x_geo, "ngetf_plus_geology") + run_transfer(enhanced, x_mag, "ngetf_plus_geology_plus_usgs_magnetic")
    summary_path = RESULTS / "paper9_full_magnetic_transfer_summary.csv"
    write_csv(summary_path, summary)
    fig_path = FIGURES / "paper9_full_magnetic_transfer_benchmark.pdf"
    draw_chart(summary, fig_path)
    metrics = {
        "purpose": "Sample the official USGS North American magnetic anomaly XYZ grid into the western-state transfer grid.",
        "source": "https://mrdata.usgs.gov/magnetic/magnetic.xyz.gz",
        "warning": "The magnetic grid covers the conterminous United States in this run; Alaska remains evaluated through the independent-province MRDS transfer test.",
        "magnetic_points_used_in_western_bbox": int(len(points)),
        "base_geology_feature_count": len(geo_names),
        "geology_plus_magnetic_feature_count": len(mag_names),
        "summary": summary,
        "files": {
            "grid": str(grid_path),
            "summary": str(summary_path),
            "figure": str(fig_path),
        },
    }
    metrics_path = RESULTS / "paper9_full_magnetic_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Full Magnetic Raster Transfer Benchmark

This benchmark samples the official USGS North American magnetic anomaly XYZ grid into the western-state transfer grid. It adds nearest anomaly, local absolute anomaly, 25 km mean, 25 km standard deviation, and 50 km local range features.

This is the first true raster geophysics layer in the paper. It is separate from the MRDS-derived geophysical-indicator text layer.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "full_magnetic_raster_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
