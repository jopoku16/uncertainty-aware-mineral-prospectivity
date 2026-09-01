import csv
import gzip
import json
import math
import re
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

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

INPUT_GRID = PROCESSED / "western_us_gold_transfer_grid_geology_magnetic.csv"
SGMC_POLY_ZIP = RAW / "usgs_sgmc_geol_poly.zip"
FAULT_GML = RAW / "usgs_sgmc_faults_western_us.gml"
GRAVITY_GZ = RAW / "usgs_isostatic_gravity_xyz.gz"

STATES = ["Nevada", "Arizona", "California", "Utah"]
WEST_BBOX = (-125.0, 31.0, -109.0, 43.0)  # lon_min, lat_min, lon_max, lat_max
RADII_KM = [5, 10, 25, 50, 100]

LITH_CATEGORIES = {
    "mapped_intrusive": ["granite", "granitic", "diorite", "monzonite", "pluton", "intrusive", "batholith", "gabbro"],
    "mapped_volcanic": ["volcanic", "basalt", "andesite", "rhyolite", "dacite", "tuff", "ash", "latite"],
    "mapped_carbonate": ["limestone", "dolomite", "carbonate", "marble"],
    "mapped_metamorphic": ["schist", "gneiss", "metamorphic", "phyllite", "slate", "quartzite", "hornfels"],
    "mapped_clastic_sedimentary": ["sandstone", "shale", "siltstone", "conglomerate", "mudstone", "sedimentary"],
    "mapped_unconsolidated": ["alluvium", "surficial", "unconsolidated", "gravel", "sand", "colluvium", "glacial"],
}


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


def intersects_bbox(shape_bbox, target_bbox):
    xmin, ymin, xmax, ymax = shape_bbox
    txmin, tymin, txmax, tymax = target_bbox
    return not (xmax < txmin or xmin > txmax or ymax < tymin or ymin > tymax)


def classify_lith(text):
    low = f" {text.lower()} "
    hits = []
    for name, terms in LITH_CATEGORIES.items():
        if any(re.search(rf"\b{re.escape(term)}", low) for term in terms):
            hits.append(name)
    return hits


def read_dbf_attributes(zf):
    data = zf.read("geol_poly.dbf")
    nrec = struct.unpack("<I", data[4:8])[0]
    header_len = struct.unpack("<H", data[8:10])[0]
    record_len = struct.unpack("<H", data[10:12])[0]
    fields = []
    off = 32
    pos = 1
    while data[off] != 13:
        name = data[off:off + 11].split(b"\0")[0].decode("ascii", errors="ignore")
        length = data[off + 16]
        fields.append((name, pos, length))
        pos += length
        off += 32
    wanted = {name: (start, length) for name, start, length in fields if name in {"STATE", "LITH62", "LITH62MINO", "UNIT_AGE"}}
    attrs = []
    base = header_len
    for i in range(nrec):
        rec = data[base + i * record_len: base + (i + 1) * record_len]
        row = {}
        for name, (start, length) in wanted.items():
            row[name] = rec[start:start + length].decode("latin1", errors="ignore").strip()
        attrs.append(row)
    return attrs


def read_sgmc_lithology_centroids():
    points = {cat: [] for cat in LITH_CATEGORIES}
    counts = {cat: 0 for cat in LITH_CATEGORIES}
    scanned = 0
    kept_polygons = 0
    with zipfile.ZipFile(SGMC_POLY_ZIP) as zf:
        attrs = read_dbf_attributes(zf)
        with zf.open("geol_poly.shp") as shp:
            shp.read(100)
            rec_idx = 0
            while True:
                header = shp.read(8)
                if len(header) < 8:
                    break
                _, content_words = struct.unpack(">2i", header)
                content = shp.read(content_words * 2)
                if len(content) < 44:
                    rec_idx += 1
                    continue
                scanned += 1
                shape_type = struct.unpack("<i", content[:4])[0]
                if shape_type != 5:
                    rec_idx += 1
                    continue
                bbox = struct.unpack("<4d", content[4:36])
                if not intersects_bbox(bbox, WEST_BBOX):
                    rec_idx += 1
                    continue
                attr = attrs[rec_idx] if rec_idx < len(attrs) else {}
                if attr.get("STATE") not in {"NV", "AZ", "CA", "UT"}:
                    rec_idx += 1
                    continue
                text = " ".join([attr.get("LITH62", ""), attr.get("LITH62MINO", ""), attr.get("UNIT_AGE", "")])
                hits = classify_lith(text)
                if not hits:
                    rec_idx += 1
                    continue
                # BBox center is a stable, cheap representative point for huge statewide polygons.
                lon = (bbox[0] + bbox[2]) / 2.0
                lat = (bbox[1] + bbox[3]) / 2.0
                if not (WEST_BBOX[0] <= lon <= WEST_BBOX[2] and WEST_BBOX[1] <= lat <= WEST_BBOX[3]):
                    rec_idx += 1
                    continue
                kept_polygons += 1
                for cat in hits:
                    points[cat].append((lat, lon))
                    counts[cat] += 1
                rec_idx += 1
    return points, counts, scanned, kept_polygons


def read_fault_points():
    text = FAULT_GML.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(text)
    ns = {"gml": "http://www.opengis.net/gml"}
    pts = []
    line_count = 0
    for node in root.findall(".//gml:posList", ns):
        vals = [parse_float(x) for x in node.text.split()] if node.text else []
        coords = []
        for i in range(0, len(vals) - 1, 2):
            lat, lon = vals[i], vals[i + 1]
            if lat is None or lon is None:
                continue
            if WEST_BBOX[1] <= lat <= WEST_BBOX[3] and WEST_BBOX[0] <= lon <= WEST_BBOX[2]:
                coords.append((lat, lon))
                pts.append((lat, lon))
        for a, b in zip(coords, coords[1:]):
            pts.append(((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))
        if coords:
            line_count += 1
    return pts, line_count


def read_xyz_subset(path, rows, margin=1.0):
    min_lat = min(float(r["latitude"]) for r in rows) - margin
    max_lat = max(float(r["latitude"]) for r in rows) + margin
    min_lon = min(float(r["longitude"]) for r in rows) - margin
    max_lon = max(float(r["longitude"]) for r in rows) + margin
    pts = []
    with gzip.open(path, "rt", errors="replace") as f:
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


def haversine_matrix(target_lat, target_lon, src_lat, src_lon):
    dlat = src_lat[None, :] - target_lat[:, None]
    dlon = src_lon[None, :] - target_lon[:, None]
    h = np.sin(dlat / 2) ** 2 + np.cos(target_lat)[:, None] * np.cos(src_lat)[None, :] * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def nearest_distance(rows, points, chunk=4000):
    if not points:
        return np.full(len(rows), 9999.0)
    src = np.asarray(points, dtype=float)
    src_lat = np.radians(src[:, 0])
    src_lon = np.radians(src[:, 1])
    tgt_lat = np.radians(np.array([float(r["latitude"]) for r in rows]))
    tgt_lon = np.radians(np.array([float(r["longitude"]) for r in rows]))
    best = np.full(len(rows), 9999.0)
    for start in range(0, len(src), chunk):
        end = min(start + chunk, len(src))
        dist = haversine_matrix(tgt_lat, tgt_lon, src_lat[start:end], src_lon[start:end])
        best = np.minimum(best, dist.min(axis=1))
    return best


def add_grid_value_features(rows, points, prefix, chunk=3500):
    enhanced = [dict(r) for r in rows]
    tgt_lat = np.radians(np.array([float(r["latitude"]) for r in rows]))
    tgt_lon = np.radians(np.array([float(r["longitude"]) for r in rows]))
    src_lat = np.radians(points[:, 0])
    src_lon = np.radians(points[:, 1])
    src_val = points[:, 2]
    nearest_dist = np.full(len(rows), 9999.0)
    nearest_val = np.full(len(rows), np.nan)
    sum25 = np.zeros(len(rows))
    sumsq25 = np.zeros(len(rows))
    count25 = np.zeros(len(rows))
    min50 = np.full(len(rows), np.inf)
    max50 = np.full(len(rows), -np.inf)
    count50 = np.zeros(len(rows))
    for start in range(0, len(points), chunk):
        end = min(start + chunk, len(points))
        dist = haversine_matrix(tgt_lat, tgt_lon, src_lat[start:end], src_lon[start:end])
        idx = np.argmin(dist, axis=1)
        local_min = dist[np.arange(len(rows)), idx]
        better = local_min < nearest_dist
        nearest_dist[better] = local_min[better]
        nearest_val[better] = src_val[start:end][idx[better]]
        vals = src_val[start:end][None, :]
        mask25 = dist <= 25.0
        sum25 += (mask25 * vals).sum(axis=1)
        sumsq25 += (mask25 * (vals ** 2)).sum(axis=1)
        count25 += mask25.sum(axis=1)
        mask50 = dist <= 50.0
        if mask50.any():
            min50 = np.minimum(min50, np.where(mask50, vals, np.inf).min(axis=1))
            max50 = np.maximum(max50, np.where(mask50, vals, -np.inf).max(axis=1))
            count50 += mask50.sum(axis=1)
    mean25 = np.divide(sum25, count25, out=np.full(len(rows), np.nan), where=count25 > 0)
    var25 = np.divide(sumsq25, count25, out=np.full(len(rows), np.nan), where=count25 > 0) - mean25 ** 2
    sd25 = np.sqrt(np.maximum(var25, 0))
    range50 = np.where(count50 > 0, max50 - min50, np.nan)
    fill = float(np.nanmean(nearest_val))
    nearest_val[np.isnan(nearest_val)] = fill
    mean25[np.isnan(mean25)] = fill
    sd25[np.isnan(sd25)] = 0.0
    range50[np.isnan(range50)] = 0.0
    for i, row in enumerate(enhanced):
        row[f"{prefix}_nearest"] = round(float(nearest_val[i]), 4)
        row[f"{prefix}_abs_nearest"] = round(float(abs(nearest_val[i])), 4)
        row[f"{prefix}_mean_25km"] = round(float(mean25[i]), 4)
        row[f"{prefix}_sd_25km"] = round(float(sd25[i]), 4)
        row[f"{prefix}_range_50km"] = round(float(range50[i]), 4)
        row[f"{prefix}_nearest_distance_km"] = round(float(nearest_dist[i]), 4)
    return enhanced


def add_spatial_layers(rows):
    lith_points, lith_counts, lith_scanned, lith_kept = read_sgmc_lithology_centroids()
    fault_points, fault_lines = read_fault_points()
    enhanced = [dict(r) for r in rows]
    for cat, pts in lith_points.items():
        dist = nearest_distance(enhanced, pts)
        for i, row in enumerate(enhanced):
            row[f"distance_to_sgmc_{cat}_km"] = round(float(dist[i]), 4)
    fault_dist = nearest_distance(enhanced, fault_points)
    for i, row in enumerate(enhanced):
        row["distance_to_sgmc_mapped_fault_km"] = round(float(fault_dist[i]), 4)
    gravity = read_xyz_subset(GRAVITY_GZ, enhanced)
    enhanced = add_grid_value_features(enhanced, gravity, "usgs_gravity")
    source = {
        "sgmc_polygon_records_scanned": lith_scanned,
        "sgmc_polygon_centroids_used": lith_kept,
        "sgmc_lithology_counts": lith_counts,
        "sgmc_fault_lines_used": fault_lines,
        "sgmc_fault_sample_points": len(fault_points),
        "gravity_points_used_in_western_bbox": int(len(gravity)),
    }
    return enhanced, source


def feature_matrix(rows, include_full=False):
    dist_cols = [c for c in rows[0] if c.startswith("distance_to_nongold_") or c.startswith("distance_to_geo_")]
    if include_full:
        dist_cols += [c for c in rows[0] if c.startswith("distance_to_sgmc_")]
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
    scalar_cols = [
        "usgs_magnetic_nearest_nt", "usgs_magnetic_abs_nearest_nt",
        "usgs_magnetic_mean_25km_nt", "usgs_magnetic_sd_25km_nt",
        "usgs_magnetic_range_50km_nt",
    ]
    if include_full:
        scalar_cols += [
            "usgs_gravity_nearest", "usgs_gravity_abs_nearest",
            "usgs_gravity_mean_25km", "usgs_gravity_sd_25km",
            "usgs_gravity_range_50km",
        ]
    for col in scalar_cols:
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


def fit_pu(rows, x, train_states, seed=818):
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
    rows = [r for r in summary if r["feature_set"] == "full_mapped_geology_fault_gravity_magnetic"]
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 42, "Mapped Geology + Fault + Gravity Stress Test")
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
    enhanced, source = add_spatial_layers(rows)
    grid_path = PROCESSED / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
    write_csv(grid_path, enhanced)
    x_prior, prior_names = feature_matrix(enhanced, include_full=False)
    x_full, full_names = feature_matrix(enhanced, include_full=True)
    summary = run_transfer(enhanced, x_prior, "geology_plus_magnetic_baseline") + run_transfer(enhanced, x_full, "full_mapped_geology_fault_gravity_magnetic")
    summary_path = RESULTS / "paper9_full_geology_fault_gravity_transfer_summary.csv"
    write_csv(summary_path, summary)
    fig_path = FIGURES / "paper9_full_geology_fault_gravity_transfer_benchmark.pdf"
    draw_chart(summary, fig_path)
    metrics = {
        "purpose": "Add mapped SGMC lithology polygons, mapped SGMC fault traces, and USGS gravity grid features to the western-state transfer benchmark.",
        "warning": "Mapped lithology is represented by distance to polygon representative points, not exact polygon containment. Fault distances use sampled GML fault vertices and segment midpoints. This is strong enough for a public-data stress test but not a substitute for company-grade GIS preprocessing.",
        "sources": {
            "sgmc_polygons": "https://mrdata.usgs.gov/geology/state/geol_poly.zip",
            "sgmc_faults_wfs": "https://mrdata.usgs.gov/services/wfs/sgmc",
            "gravity_grid": "https://mrdata.usgs.gov/gravity/bouguer/",
        },
        "source_counts": source,
        "baseline_feature_count": len(prior_names),
        "full_feature_count": len(full_names),
        "summary": summary,
        "files": {
            "grid": str(grid_path),
            "summary": str(summary_path),
            "figure": str(fig_path),
        },
    }
    metrics_path = RESULTS / "paper9_full_geology_fault_gravity_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Full Geology, Fault, and Gravity Transfer Benchmark

This benchmark adds three hard public geoscience layers:

- SGMC mapped lithology polygon representative points.
- SGMC mapped fault traces from the USGS WFS service.
- USGS gravity anomaly grid features.

It is a public-data stress test. A company should replace the simplified polygon representative-point features with exact polygon containment and local line-density features in a production GIS workflow.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "full_geology_fault_gravity_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
