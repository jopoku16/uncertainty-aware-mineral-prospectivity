import csv
import json
import math
import re
import zipfile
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

MRDS_ZIP = RAW / "mrds_flat_csv.zip"
BASE_GRID = PROCESSED / "western_us_gold_transfer_grid.csv"

STATES = {
    "Nevada": {"abbr": "NV", "lat": (35.0, 42.0), "lon": (-120.2, -114.0)},
    "Arizona": {"abbr": "AZ", "lat": (31.2, 37.1), "lon": (-115.2, -109.0)},
    "California": {"abbr": "CA", "lat": (32.5, 42.1), "lon": (-124.6, -114.0)},
    "Utah": {"abbr": "UT", "lat": (36.9, 42.1), "lon": (-114.1, -109.0)},
}

RADII_KM = [5, 10, 25, 50, 100]

GEO_CATEGORIES = {
    "fault_structure": [
        "fault", "shear", "fracture", "fissure", "breccia", "brecciated",
        "stockwork", "vein", "contact", "lineament", "zone",
    ],
    "intrusive_plutonic": [
        "intrusive", "granite", "granodiorite", "diorite", "monzonite",
        "pluton", "porphyry", "quartz monzonite", "batholith",
    ],
    "volcanic": [
        "volcanic", "rhyolite", "andesite", "basalt", "dacite", "latite",
        "tuff", "ignimbrite", "ash flow",
    ],
    "carbonate_sedimentary": [
        "limestone", "dolomite", "carbonate", "sandstone", "shale",
        "siltstone", "conglomerate", "sedimentary",
    ],
    "metamorphic": [
        "schist", "gneiss", "slate", "phyllite", "marble", "quartzite",
        "metamorphic", "hornfels",
    ],
    "alteration": [
        "alteration", "silic", "argillic", "propylitic", "sericit",
        "chlorit", "kaolin", "alunit", "oxid", "limonit", "pyrit",
    ],
    "geophysical_indicator": [
        "magnetite", "magnetic", "aeromagnetic", "gravity", "geophysical",
        "radiometric", "resistivity", "induced polarization", " ip ",
    ],
}


def parse_float(value, default=None):
    try:
        if value is None:
            return default
        text = str(value).strip().replace("<", "").replace(">", "").replace("=", "")
        if not text:
            return default
        return float(text)
    except ValueError:
        return default


def state_for(lat, lon):
    for state, box in STATES.items():
        if box["lat"][0] <= lat <= box["lat"][1] and box["lon"][0] <= lon <= box["lon"][1]:
            return state
    return None


def is_gold(text):
    low = f" {text.lower()} "
    return bool(re.search(r"\bgold\b|\bau\b", low))


def choose_coord_fields(fields):
    low = {f.lower(): f for f in fields if f}
    lat = next((low[x] for x in ["latitude", "lat", "y"] if x in low), None)
    lon = next((low[x] for x in ["longitude", "lon", "long", "x"] if x in low), None)
    return lat, lon


def category_hits(text):
    low = f" {text.lower()} "
    hits = []
    for category, terms in GEO_CATEGORIES.items():
        for term in terms:
            if term.startswith(" ") or term.endswith(" "):
                if term in low:
                    hits.append(category)
                    break
            elif re.search(rf"\b{re.escape(term)}", low):
                hits.append(category)
                break
    return hits


def read_mrds_geo_points():
    with zipfile.ZipFile(MRDS_ZIP) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt", ".tsv"))]
        member = sorted(members, key=lambda n: zf.getinfo(n).file_size, reverse=True)[0]
        sample = zf.open(member).read(8192).decode("utf-8", errors="replace")
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        raw = zf.open(member)
        reader = csv.DictReader((line.decode("utf-8", errors="replace") for line in raw), delimiter=delim)
        lat_field, lon_field = choose_coord_fields(reader.fieldnames or [])
        fields = [
            "dep_type", "ore", "gangue", "other_matl", "orebody_fm", "model",
            "alteration", "ore_ctrl", "hrock_unit", "hrock_type", "arock_unit",
            "arock_type", "structure", "tectonic", "discr",
        ]
        points = {state: {cat: [] for cat in GEO_CATEGORIES} for state in STATES}
        counts = {state: {cat: 0 for cat in GEO_CATEGORIES} for state in STATES}
        scanned = 0
        used = 0
        for row in reader:
            scanned += 1
            lat = parse_float(row.get(lat_field))
            lon = parse_float(row.get(lon_field))
            if lat is None or lon is None:
                continue
            state = state_for(lat, lon)
            if state is None:
                continue
            text = " ".join(str(row.get(f, "")) for f in fields)
            all_text = " ".join(str(v) for v in row.values() if v is not None)
            if is_gold(all_text):
                continue
            hits = category_hits(text)
            if not hits:
                continue
            used += 1
            for cat in hits:
                points[state][cat].append((lat, lon))
                counts[state][cat] += 1
        return points, counts, scanned, used


def read_grid():
    with BASE_GRID.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["latitude"] = parse_float(row["latitude"])
        row["longitude"] = parse_float(row["longitude"])
        row["known_gold_positive"] = int(row["known_gold_positive"])
    return rows


def nearest_many(grid_lats, grid_lons, points, chunk=4000):
    if not points:
        return np.full(len(grid_lats), 9999.0)
    pts = np.asarray(points, dtype=float)
    plat = np.radians(pts[:, 0])
    plon = np.radians(pts[:, 1])
    glat = np.radians(np.asarray(grid_lats, dtype=float))
    glon = np.radians(np.asarray(grid_lons, dtype=float))
    best = np.full(len(glat), 9999.0)
    for start in range(0, len(pts), chunk):
        end = min(start + chunk, len(pts))
        dlat = plat[start:end][None, :] - glat[:, None]
        dlon = plon[start:end][None, :] - glon[:, None]
        h = np.sin(dlat / 2) ** 2 + np.cos(glat)[:, None] * np.cos(plat[start:end])[None, :] * np.sin(dlon / 2) ** 2
        dist = 6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))
        best = np.minimum(best, dist.min(axis=1))
    return best


def add_geo_distances(rows, geo_points):
    enhanced = [dict(r) for r in rows]
    for state in STATES:
        idx = [i for i, r in enumerate(enhanced) if r["state"] == state]
        lats = np.array([enhanced[i]["latitude"] for i in idx])
        lons = np.array([enhanced[i]["longitude"] for i in idx])
        for cat in GEO_CATEGORIES:
            dist = nearest_many(lats, lons, geo_points[state][cat])
            for local, global_idx in enumerate(idx):
                enhanced[global_idx][f"distance_to_geo_{cat}_km"] = round(float(dist[local]), 3)
    return enhanced


def feature_matrix(rows, include_geo=False):
    base_cols = [c for c in rows[0] if c.startswith("distance_to_nongold_")]
    geo_cols = [c for c in rows[0] if c.startswith("distance_to_geo_")] if include_geo else []
    cols = base_cols + geo_cols
    parts = []
    names = []
    n = len(rows)
    for col in cols:
        dist = np.array([parse_float(r.get(col), 9999.0) for r in rows], dtype=float)
        for radius in RADII_KM:
            parts.append(np.exp(-dist / radius).reshape(n, 1))
            names.append(f"{col}_kernel_{radius}km")
        parts.append((1.0 / (1.0 + dist)).reshape(n, 1))
        names.append(f"{col}_inverse")
    x = np.hstack(parts)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, names


def train_logistic(x, y, epochs=250, lr=0.08, l2=0.04):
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
    xb = np.column_stack([np.ones(len(x)), x])
    z = np.clip(xb @ w, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def fit_pu(rows, x, train_states, seed=123):
    rng = np.random.default_rng(seed)
    y = np.array([r["known_gold_positive"] for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["state"] in train_states])
    pos = train[y[train] == 1]
    unl = train[y[train] == 0]
    preds = []
    for _ in range(8):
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
    rank_sum = ranks[labels[order] == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def top_metrics(labels, scores, frac=0.10):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores)
    order = np.argsort(scores)[::-1]
    k = max(1, round(len(labels) * frac))
    top = order[:k]
    overall = labels.mean()
    rate = labels[top].mean()
    return {
        "cells": int(k),
        "known_positive_rate": float(rate),
        "overall_known_positive_rate": float(overall),
        "enrichment": float(rate / overall) if overall else None,
        "known_positive_count": int(labels[top].sum()),
    }


def run_transfer(rows, x, feature_set):
    y = np.array([r["known_gold_positive"] for r in rows])
    out = []
    forecasts = {}
    uncertainties = {}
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
        forecasts[test_state] = pred
        uncertainties[test_state] = unc
    return out, forecasts, uncertainties


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def draw_chart(summary, out):
    rows = [r for r in summary if r["feature_set"] == "ngetf_plus_geology_structure_geophysics"]
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 42, "Geology-Enhanced Cross-State Transfer")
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
    for p in [PROCESSED, RESULTS, FIGURES, NOTES]:
        p.mkdir(parents=True, exist_ok=True)
    rows = read_grid()
    geo_points, geo_counts, scanned, used = read_mrds_geo_points()
    enhanced = add_geo_distances(rows, geo_points)
    enhanced_path = PROCESSED / "western_us_gold_transfer_grid_geology_enhanced.csv"
    write_csv(enhanced_path, enhanced)

    x_base, base_names = feature_matrix(enhanced, include_geo=False)
    x_geo, geo_names = feature_matrix(enhanced, include_geo=True)
    base_summary, _, _ = run_transfer(enhanced, x_base, "ngetf_only")
    geo_summary, geo_forecasts, geo_unc = run_transfer(enhanced, x_geo, "ngetf_plus_geology_structure_geophysics")
    summary = base_summary + geo_summary
    summary_path = RESULTS / "paper9_geology_enhanced_transfer_summary.csv"
    write_csv(summary_path, summary)

    # Build a company-style new-region target list from the geology-enhanced model.
    targets = []
    for test_state, pred in geo_forecasts.items():
        unc = geo_unc[test_state]
        idx = [i for i, r in enumerate(enhanced) if r["state"] == test_state and r["known_gold_positive"] == 0]
        ranked = sorted(idx, key=lambda i: (pred[i] * (1 - min(unc[i] / 0.08, 1.0) * 0.45), pred[i]), reverse=True)
        chosen = []
        for i in ranked:
            row = enhanced[i]
            ok = True
            for prev in chosen:
                dlat = math.radians(float(row["latitude"]) - float(prev["latitude"]))
                dlon = math.radians(float(row["longitude"]) - float(prev["longitude"]))
                lat1 = math.radians(float(row["latitude"]))
                lat2 = math.radians(float(prev["latitude"]))
                h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
                if 6371.0 * 2 * math.asin(math.sqrt(h)) < 20:
                    ok = False
                    break
            if not ok:
                continue
            out = {
                "state": test_state,
                "rank": len(chosen) + 1,
                "grid_id": row["grid_id"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "geology_enhanced_probability": round(float(pred[i]), 6),
                "geology_enhanced_uncertainty": round(float(unc[i]), 6),
                "risk_adjusted_probability": round(float(pred[i]) * (1 - min(float(unc[i]) / 0.08, 1.0) * 0.45), 6),
                "distance_to_geo_fault_structure_km": row["distance_to_geo_fault_structure_km"],
                "distance_to_geo_intrusive_plutonic_km": row["distance_to_geo_intrusive_plutonic_km"],
                "distance_to_geo_alteration_km": row["distance_to_geo_alteration_km"],
                "distance_to_geo_geophysical_indicator_km": row["distance_to_geo_geophysical_indicator_km"],
            }
            chosen.append(row)
            targets.append(out)
            if len(chosen) >= 40:
                break
    targets_path = RESULTS / "paper9_geology_enhanced_new_region_targets.csv"
    write_csv(targets_path, targets)

    fig_path = FIGURES / "paper9_geology_enhanced_transfer_benchmark.pdf"
    draw_chart(summary, fig_path)
    metrics = {
        "purpose": "Add real MRDS-derived structural, lithologic, alteration, and geophysical-indicator layers to the cross-state transfer test.",
        "warning": "These are MRDS-derived evidence layers, not full-resolution magnetic/gravity rasters. They strengthen geological context but do not prove gold presence.",
        "mrds_records_scanned": scanned,
        "non_gold_geo_records_used": used,
        "geo_category_counts": geo_counts,
        "base_features": len(base_names),
        "geology_enhanced_features": len(geo_names),
        "summary": summary,
        "files": {
            "enhanced_grid": str(enhanced_path),
            "summary": str(summary_path),
            "targets": str(targets_path),
            "figure": str(fig_path),
        },
    }
    metrics_path = RESULTS / "paper9_geology_enhanced_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Geology-Enhanced Transfer Benchmark

This benchmark adds real structural, lithologic, alteration, and geophysical-indicator layers parsed from MRDS fields such as ore control, host rock, associated rock, structure, tectonic setting, alteration, ore, and gangue.

It is stronger than the earlier NGETF-only transfer test, but it is still honest: these are MRDS-derived evidence layers, not full-resolution gravity or magnetic rasters.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "geology_enhanced_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
