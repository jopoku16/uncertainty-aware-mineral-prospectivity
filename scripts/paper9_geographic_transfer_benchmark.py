import csv
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas


PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"

MRDS_ZIP = RAW / "mrds_flat_csv.zip"
RADII_KM = [5, 10, 25, 50, 100]
STATES = {
    "Nevada": {"abbr": "NV", "lat": (35.0, 42.0), "lon": (-120.2, -114.0)},
    "Arizona": {"abbr": "AZ", "lat": (31.2, 37.1), "lon": (-115.2, -109.0)},
    "California": {"abbr": "CA", "lat": (32.5, 42.1), "lon": (-124.6, -114.0)},
    "Utah": {"abbr": "UT", "lat": (36.9, 42.1), "lon": (-114.1, -109.0)},
}

CRITICAL_GROUPS = {
    "copper": ["copper", "cu"],
    "lithium": ["lithium", "li"],
    "nickel": ["nickel", "ni"],
    "cobalt": ["cobalt", "co"],
    "rare_earth": ["rare earth", "ree", "yttrium", "lanthanum", "cerium", "neodymium"],
    "uranium": ["uranium", "u"],
    "manganese": ["manganese", "mn"],
    "tungsten": ["tungsten", "w"],
    "molybdenum": ["molybdenum", "mo"],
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
    text = f" {text.lower()} "
    return bool(re.search(r"\bgold\b|\bau\b", text))


def group_for(text):
    low = f" {text.lower()} "
    hits = []
    for group, keys in CRITICAL_GROUPS.items():
        for key in keys:
            if re.search(rf"\b{re.escape(key)}\b", low):
                hits.append(group)
                break
    return hits


def choose_coord_fields(fields):
    low = {f.lower(): f for f in fields if f}
    lat = next((low[x] for x in ["latitude", "lat", "y"] if x in low), None)
    lon = next((low[x] for x in ["longitude", "lon", "long", "x"] if x in low), None)
    return lat, lon


def read_mrds_points():
    with zipfile.ZipFile(MRDS_ZIP) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt", ".tsv"))]
        sizes = {i.filename: i.file_size for i in zf.infolist()}
        member = sorted(members, key=lambda n: sizes.get(n, 0), reverse=True)[0]
        sample = zf.open(member).read(8192).decode("utf-8", errors="replace")
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        raw = zf.open(member)
        reader = csv.DictReader((line.decode("utf-8", errors="replace") for line in raw), delimiter=delim)
        lat_field, lon_field = choose_coord_fields(reader.fieldnames or [])
        gold = []
        context = {state: {g: [] for g in CRITICAL_GROUPS} for state in STATES}
        context_all = {state: [] for state in STATES}
        total = 0
        for row in reader:
            total += 1
            lat = parse_float(row.get(lat_field))
            lon = parse_float(row.get(lon_field))
            if lat is None or lon is None:
                continue
            state = state_for(lat, lon)
            if state is None:
                continue
            text = " ".join(str(v) for v in row.values() if v is not None)
            if is_gold(text):
                gold.append({"state": state, "latitude": lat, "longitude": lon})
                continue
            groups = group_for(text)
            for g in groups:
                context[state][g].append((lat, lon))
                context_all[state].append((lat, lon))
        return gold, context, context_all, total


def haversine_km(lat1, lon1, lat2, lon2):
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = rlat2 - rlat1
    dlon = math.radians(lon2 - lon1)
    h = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def nearest_distance(lat, lon, points):
    if not points:
        return 9999.0
    best = 9999.0
    for plat, plon in points:
        d = haversine_km(lat, lon, plat, plon)
        if d < best:
            best = d
    return best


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


def build_grid(gold_points, context, context_all, step=0.25):
    by_state_gold = {s: [] for s in STATES}
    for p in gold_points:
        by_state_gold[p["state"]].append((p["latitude"], p["longitude"]))
    rows = []
    for state, box in STATES.items():
        lats = np.arange(box["lat"][0], box["lat"][1] + 1e-9, step)
        lons = np.arange(box["lon"][0], box["lon"][1] + 1e-9, step)
        coords = [(float(lat), float(lon)) for lat in lats for lon in lons]
        glats = np.array([c[0] for c in coords])
        glons = np.array([c[1] for c in coords])
        dgold = nearest_many(glats, glons, by_state_gold[state])
        dall = nearest_many(glats, glons, context_all[state])
        dgroups = {group: nearest_many(glats, glons, context[state][group]) for group in CRITICAL_GROUPS}
        for idx, (lat, lon) in enumerate(coords, 1):
            row = {
                "grid_id": f"{STATES[state]['abbr']}_{idx:05d}",
                "state": state,
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "known_gold_positive": int(dgold[idx - 1] <= 5.0),
                "distance_to_nearest_gold_km": round(float(dgold[idx - 1]), 3),
                "distance_to_nongold_all_critical_km": round(float(dall[idx - 1]), 3),
            }
            for group in CRITICAL_GROUPS:
                row[f"distance_to_nongold_{group}_km"] = round(float(dgroups[group][idx - 1]), 3)
            rows.append(row)
    return rows


def feature_matrix(rows):
    cols = ["distance_to_nongold_all_critical_km"] + [f"distance_to_nongold_{g}_km" for g in CRITICAL_GROUPS]
    parts = []
    names = []
    n = len(rows)
    for col in cols:
        dist = np.array([float(r[col]) for r in rows])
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


def top_metrics(labels, scores, frac=0.1):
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


def fit_pu_transfer(rows, x, train_states, seed=42):
    rng = np.random.default_rng(seed)
    train_idx = np.array([i for i, r in enumerate(rows) if r["state"] in train_states])
    y_all = np.array([int(r["known_gold_positive"]) for r in rows])
    pos = train_idx[y_all[train_idx] == 1]
    unl = train_idx[y_all[train_idx] == 0]
    if len(pos) == 0 or len(unl) == 0:
        raise ValueError(f"Training states have insufficient labels: {train_states}")
    preds = []
    for _ in range(8):
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        w = train_logistic(x[fit], y_all[fit])
        preds.append(predict(w, x))
    stack = np.vstack(preds)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


def diversified_targets(rows, scores, uncertainty, target_state, n=50, min_km=20):
    candidates = []
    for i, r in enumerate(rows):
        if r["state"] != target_state or int(r["known_gold_positive"]) == 1:
            continue
        risk_adjusted = float(scores[i]) * (1.0 - min(float(uncertainty[i]) / 0.08, 1.0) * 0.45)
        item = dict(r)
        item["transfer_probability"] = round(float(scores[i]), 6)
        item["transfer_uncertainty"] = round(float(uncertainty[i]), 6)
        item["risk_adjusted_probability"] = round(risk_adjusted, 6)
        candidates.append(item)
    candidates.sort(key=lambda r: (r["risk_adjusted_probability"], r["transfer_probability"]), reverse=True)
    chosen = []
    for row in candidates:
        ok = True
        for prev in chosen:
            if haversine_km(float(row["latitude"]), float(row["longitude"]), float(prev["latitude"]), float(prev["longitude"])) < min_km:
                ok = False
                break
        if ok:
            row["rank"] = len(chosen) + 1
            chosen.append(row)
        if len(chosen) >= n:
            break
    return chosen


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def draw_transfer_chart(rows, out):
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 45, "Cross-State Gold Prospectivity Transfer Test")
    y = h - 110
    x0, bw = 270, 330
    for row in rows:
        c.setFont("Helvetica-Bold", 11)
        c.setFillColor(colors.black)
        c.drawRightString(x0 - 15, y + 8, row["test_state"])
        c.setFont("Helvetica", 10)
        c.drawRightString(x0 - 15, y - 12, "train: " + row["train_states"])
        for j, (label, value, scale, color) in enumerate([
            ("AUC", row["auc"], 1.0, "#2166ac"),
            ("Top-10 enrichment", row["top10_enrichment"], max(r["top10_enrichment"] for r in rows), "#b2182b"),
        ]):
            yy = y - j * 24
            c.setFillColor(colors.black)
            c.drawString(x0 + bw + 12, yy + 2, f"{label}: {value:.3f}" if label == "AUC" else f"{label}: {value:.2f}x")
            c.setFillColor(colors.HexColor("#eeeeee"))
            c.rect(x0, yy, bw, 12, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(color))
            c.rect(x0, yy, bw * (value / scale), 12, fill=1, stroke=0)
        y -= 105
    c.showPage()
    c.save()


def main():
    for p in [PROCESSED, RESULTS, FIGURES, NOTES]:
        p.mkdir(parents=True, exist_ok=True)
    gold, context, context_all, total = read_mrds_points()
    rows = build_grid(gold, context, context_all)
    grid_path = PROCESSED / "western_us_gold_transfer_grid.csv"
    write_csv(grid_path, rows)
    x, names = feature_matrix(rows)
    y = np.array([int(r["known_gold_positive"]) for r in rows])

    summary = []
    all_forecast_rows = []
    for test_state in STATES:
        train_states = [s for s in STATES if s != test_state]
        pred, unc = fit_pu_transfer(rows, x, train_states)
        test_idx = [i for i, r in enumerate(rows) if r["state"] == test_state]
        labels = y[test_idx]
        scores = pred[test_idx]
        tm = top_metrics(labels, scores, 0.10)
        item = {
            "test_state": test_state,
            "train_states": ", ".join(train_states),
            "test_cells": len(test_idx),
            "test_positive_cells": int(labels.sum()),
            "auc": auc(labels, scores),
            "top10_known_positive_rate": tm["known_positive_rate"],
            "test_overall_known_positive_rate": tm["overall_known_positive_rate"],
            "top10_enrichment": tm["enrichment"],
            "top10_known_positive_count": tm["known_positive_count"],
        }
        summary.append(item)
        targets = diversified_targets(rows, pred, unc, test_state, n=50, min_km=20)
        path = RESULTS / f"paper9_transfer_{test_state.lower()}_new_region_targets.csv"
        write_csv(path, targets)
        for target in targets:
            target = dict(target)
            target["test_state"] = test_state
            all_forecast_rows.append(target)

    summary_path = RESULTS / "paper9_cross_state_transfer_summary.csv"
    write_csv(summary_path, summary)
    all_targets_path = RESULTS / "paper9_cross_state_new_region_target_portfolio.csv"
    write_csv(all_targets_path, all_forecast_rows)
    fig_path = FIGURES / "paper9_cross_state_transfer_benchmark.pdf"
    draw_transfer_chart(summary, fig_path)
    metrics = {
        "purpose": "Train on known western regions and test whether the NGETF engine transfers to a held-out new region.",
        "warning": "This is not a discovery claim. It tests whether ranked prospectivity transfers across state-scale geography.",
        "mrds_records_scanned": total,
        "features": len(names),
        "states": list(STATES.keys()),
        "summary": summary,
        "files": {
            "grid": str(grid_path),
            "summary": str(summary_path),
            "new_region_targets": str(all_targets_path),
            "figure": str(fig_path),
        },
    }
    metrics_path = RESULTS / "paper9_cross_state_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Cross-State Geographic Transfer Benchmark

This benchmark asks the company question directly:

If the model is trained in known western mining regions, can it still rank gold-favorable cells in a new held-out geography?

The test holds out one state at a time. The model trains on the other three states and forecasts the held-out state.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "cross_state_geographic_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
