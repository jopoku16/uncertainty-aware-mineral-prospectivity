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

RADII_KM = [10, 25, 50, 100, 200]
POSITIVE_RADIUS_KM = 20.0
GRID_STEP_DEG = 0.50

PROVINCES = {
    "Western_US": {"lat": (31.0, 42.5), "lon": (-124.8, -109.0), "states": {"Nevada", "Arizona", "California", "Utah"}},
    "Alaska": {"lat": (54.0, 71.0), "lon": (-170.0, -130.0), "states": {"Alaska"}},
    "Northern_Rockies": {"lat": (42.5, 49.2), "lon": (-117.0, -104.0), "states": {"Idaho", "Montana"}},
}

MINERAL_GROUPS = {
    "copper": ["copper", "cu"],
    "silver": ["silver", "ag"],
    "lead_zinc": ["lead", "zinc", "pb", "zn"],
    "molybdenum_tungsten": ["molybdenum", "molybdenite", "mo", "tungsten", "wolfram", "w"],
    "uranium": ["uranium", "u"],
    "rare_earth": ["rare earth", "ree", "lanthan", "cerium", "neodymium", "yttrium"],
    "nickel_cobalt": ["nickel", "cobalt", "ni", "co"],
    "tin": ["tin", "sn"],
}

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

TEXT_FIELDS = [
    "dep_type", "ore", "gangue", "other_matl", "orebody_fm", "model",
    "alteration", "ore_ctrl", "hrock_unit", "hrock_type", "arock_unit",
    "arock_type", "structure", "tectonic", "discr", "commod1", "commod2", "commod3",
]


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


def in_box(lat, lon, box):
    return box["lat"][0] <= lat <= box["lat"][1] and box["lon"][0] <= lon <= box["lon"][1]


def province_for(lat, lon, state):
    state = (state or "").strip()
    for name, box in PROVINCES.items():
        if in_box(lat, lon, box) and (not box["states"] or state in box["states"]):
            return name
    return None


def text_has(text, terms):
    low = f" {text.lower()} "
    for term in terms:
        if term.startswith(" ") or term.endswith(" "):
            if term in low:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", low):
            return True
    return False


def is_gold(text):
    return text_has(text, ["gold", "au"])


def category_hits(text):
    return [cat for cat, terms in GEO_CATEGORIES.items() if text_has(text, terms)]


def mineral_hits(text):
    return [group for group, terms in MINERAL_GROUPS.items() if text_has(text, terms)]


def read_mrds_points():
    gold = {p: [] for p in PROVINCES}
    minerals = {p: {g: [] for g in MINERAL_GROUPS} for p in PROVINCES}
    geology = {p: {g: [] for g in GEO_CATEGORIES} for p in PROVINCES}
    counts = {p: {"gold": 0, "nongold_mineral": 0, "geology": 0} for p in PROVINCES}
    scanned = 0
    with zipfile.ZipFile(MRDS_ZIP) as zf:
        with zf.open("mrds.csv") as raw:
            reader = csv.DictReader((line.decode("utf-8", errors="replace") for line in raw))
            for row in reader:
                scanned += 1
                lat = parse_float(row.get("latitude"))
                lon = parse_float(row.get("longitude"))
                if lat is None or lon is None:
                    continue
                province = province_for(lat, lon, row.get("state"))
                if province is None:
                    continue
                text = " ".join(str(row.get(f, "")) for f in TEXT_FIELDS)
                full_text = " ".join(str(v) for v in row.values() if v is not None)
                if is_gold(full_text):
                    gold[province].append((lat, lon))
                    counts[province]["gold"] += 1
                    continue
                mhits = mineral_hits(text)
                ghits = category_hits(text)
                if mhits:
                    counts[province]["nongold_mineral"] += 1
                    for group in mhits:
                        minerals[province][group].append((lat, lon))
                if ghits:
                    counts[province]["geology"] += 1
                    for group in ghits:
                        geology[province][group].append((lat, lon))
    return gold, minerals, geology, counts, scanned


def haversine_many(grid_lats, grid_lons, points, chunk=2500):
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


def build_grid(gold, minerals, geology):
    rows = []
    for province, box in PROVINCES.items():
        lats = np.arange(box["lat"][0], box["lat"][1] + 1e-9, GRID_STEP_DEG)
        lons = np.arange(box["lon"][0], box["lon"][1] + 1e-9, GRID_STEP_DEG)
        coords = [(float(lat), float(lon)) for lat in lats for lon in lons]
        glat = np.array([c[0] for c in coords])
        glon = np.array([c[1] for c in coords])
        gold_dist = haversine_many(glat, glon, gold[province])
        dist_cols = {}
        for group in MINERAL_GROUPS:
            dist_cols[f"distance_to_nongold_{group}_km"] = haversine_many(glat, glon, minerals[province][group])
        for group in GEO_CATEGORIES:
            dist_cols[f"distance_to_geo_{group}_km"] = haversine_many(glat, glon, geology[province][group])
        for i, (lat, lon) in enumerate(coords):
            row = {
                "grid_id": f"{province}_{i:05d}",
                "province": province,
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "known_gold_positive": int(gold_dist[i] <= POSITIVE_RADIUS_KM),
                "distance_to_gold_km": round(float(gold_dist[i]), 3),
            }
            for col, values in dist_cols.items():
                row[col] = round(float(values[i]), 3)
            rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_matrix(rows):
    cols = [c for c in rows[0] if c.startswith("distance_to_nongold_") or c.startswith("distance_to_geo_")]
    blocks = []
    names = []
    n = len(rows)
    for col in cols:
        dist = np.array([float(r[col]) for r in rows], dtype=float)
        for radius in RADII_KM:
            blocks.append(np.exp(-dist / radius).reshape(n, 1))
            names.append(f"{col}_kernel_{radius}km")
        blocks.append((1.0 / (1.0 + dist)).reshape(n, 1))
        names.append(f"{col}_inverse")
    x = np.hstack(blocks)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, names


def train_logistic(x, y, epochs=350, lr=0.06, l2=0.05):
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


def fit_pu(rows, x, train_province, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["province"] == train_province])
    pos = train[y[train] == 1]
    unl = train[y[train] == 0]
    preds = []
    for _ in range(12):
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


def top_metrics(labels, scores, frac):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores)[::-1]
    k = max(1, round(len(labels) * frac))
    top = order[:k]
    rate = float(labels[top].mean())
    overall = float(labels.mean())
    return {
        "cells": int(k),
        "known_positive_count": int(labels[top].sum()),
        "known_positive_rate": rate,
        "overall_known_positive_rate": overall,
        "enrichment": float(rate / overall) if overall else None,
    }


def transfer_tests(rows, x):
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    summary = []
    all_predictions = {}
    for train_province, test_province in [
        ("Western_US", "Alaska"),
        ("Alaska", "Western_US"),
        ("Western_US", "Northern_Rockies"),
        ("Northern_Rockies", "Western_US"),
    ]:
        pred, unc = fit_pu(rows, x, train_province)
        idx = [i for i, r in enumerate(rows) if r["province"] == test_province]
        labels = y[idx]
        scores = pred[idx]
        tm10 = top_metrics(labels, scores, 0.10)
        tm05 = top_metrics(labels, scores, 0.05)
        summary.append({
            "train_province": train_province,
            "test_province": test_province,
            "test_cells": len(idx),
            "test_positive_cells": int(labels.sum()),
            "auc": auc(labels, scores),
            "top5_known_positive_rate": tm05["known_positive_rate"],
            "top5_enrichment": tm05["enrichment"],
            "top10_known_positive_rate": tm10["known_positive_rate"],
            "test_overall_known_positive_rate": tm10["overall_known_positive_rate"],
            "top10_enrichment": tm10["enrichment"],
            "top10_known_positive_count": tm10["known_positive_count"],
        })
        all_predictions[(train_province, test_province)] = (pred, unc)
    return summary, all_predictions


def target_list(rows, pred, unc, test_province="Alaska", min_spacing_km=40, limit=75):
    idx = [i for i, r in enumerate(rows) if r["province"] == test_province and int(r["known_gold_positive"]) == 0]
    ranked = sorted(idx, key=lambda i: (pred[i] * (1 - min(unc[i] / 0.10, 1.0) * 0.50), pred[i]), reverse=True)
    chosen = []
    out = []
    for i in ranked:
        row = rows[i]
        ok = True
        for prev in chosen:
            d = haversine_many(np.array([float(row["latitude"])]), np.array([float(row["longitude"])]), [(float(prev["latitude"]), float(prev["longitude"]))])[0]
            if d < min_spacing_km:
                ok = False
                break
        if not ok:
            continue
        chosen.append(row)
        out.append({
            "rank": len(out) + 1,
            "province": test_province,
            "grid_id": row["grid_id"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "forecast_probability": round(float(pred[i]), 6),
            "model_uncertainty": round(float(unc[i]), 6),
            "risk_adjusted_probability": round(float(pred[i] * (1 - min(unc[i] / 0.10, 1.0) * 0.50)), 6),
            "distance_to_nearest_known_gold_km": row["distance_to_gold_km"],
            "distance_to_fault_or_structure_context_km": row["distance_to_geo_fault_structure_km"],
            "distance_to_intrusive_context_km": row["distance_to_geo_intrusive_plutonic_km"],
            "distance_to_alteration_context_km": row["distance_to_geo_alteration_km"],
            "distance_to_geophysical_indicator_context_km": row["distance_to_geo_geophysical_indicator_km"],
        })
        if len(out) >= limit:
            break
    return out


def draw_chart(summary, out):
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 40, "Independent Province Transfer Test")
    c.setFont("Helvetica", 11)
    c.drawCentredString(w / 2, h - 62, "Same model class, same MRDS feature recipe, different gold province")
    y = h - 125
    x0, bw = 280, 340
    max_enrich = max(r["top10_enrichment"] for r in summary if r["top10_enrichment"] is not None)
    for row in summary:
        label = f"Train {row['train_province']} -> test {row['test_province']}"
        c.setFont("Helvetica-Bold", 11)
        c.setFillColor(colors.black)
        c.drawRightString(x0 - 15, y + 7, label)
        for j, (name, value, scale, color) in enumerate([
            ("AUC", row["auc"], 1.0, "#2166ac"),
            ("Top-10 enrichment", row["top10_enrichment"], max_enrich, "#b2182b"),
        ]):
            yy = y - j * 28
            c.setFillColor(colors.HexColor("#eeeeee"))
            c.rect(x0, yy, bw, 14, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(color))
            c.rect(x0, yy, bw * (value / scale), 14, fill=1, stroke=0)
            c.setFillColor(colors.black)
            c.setFont("Helvetica", 10)
            suffix = f"{value:.3f}" if name == "AUC" else f"{value:.2f}x"
            c.drawString(x0 + bw + 14, yy + 2, f"{name}: {suffix}")
        y -= 120
    c.showPage()
    c.save()


def main():
    for folder in [PROCESSED, RESULTS, FIGURES, NOTES]:
        folder.mkdir(parents=True, exist_ok=True)
    gold, minerals, geology, source_counts, scanned = read_mrds_points()
    rows = build_grid(gold, minerals, geology)
    grid_path = PROCESSED / "paper9_independent_province_wus_alaska_northern_rockies_grid.csv"
    write_csv(grid_path, rows)
    x, feature_names = make_matrix(rows)
    summary, predictions = transfer_tests(rows, x)
    summary_path = RESULTS / "paper9_independent_province_transfer_summary.csv"
    write_csv(summary_path, summary)
    pred, unc = predictions[("Western_US", "Alaska")]
    targets = target_list(rows, pred, unc, test_province="Alaska")
    targets_path = RESULTS / "paper9_alaska_new_province_targets.csv"
    write_csv(targets_path, targets)
    nr_pred, nr_unc = predictions[("Western_US", "Northern_Rockies")]
    nr_targets_path = RESULTS / "paper9_northern_rockies_new_province_targets.csv"
    write_csv(nr_targets_path, target_list(rows, nr_pred, nr_unc, test_province="Northern_Rockies"))
    fig_path = FIGURES / "paper9_independent_province_transfer.pdf"
    draw_chart(summary, fig_path)
    metrics = {
        "purpose": "Independent province transfer test for company-style gold prospectivity forecasting across Alaska and the Northern Rockies.",
        "method": "Build equal-step grids for the western United States, Alaska, and Idaho-Montana Northern Rockies; label known-gold cells from MRDS within 20 km; build non-gold mineral and MRDS-derived geology/geophysical context features; train bagged PU logistic models in one province; and test the other province.",
        "warning": "This is a prospectivity ranking benchmark. It is not a proof of economic gold reserves, and the geophysical layer is a MRDS-derived indicator layer unless full magnetic/gravity grids are separately ingested.",
        "mrds_records_scanned": scanned,
        "source_counts": source_counts,
        "grid_step_degrees": GRID_STEP_DEG,
        "positive_radius_km": POSITIVE_RADIUS_KM,
        "feature_count": len(feature_names),
        "summary": summary,
        "files": {
            "grid": str(grid_path),
            "summary": str(summary_path),
            "alaska_targets": str(targets_path),
            "northern_rockies_targets": str(nr_targets_path),
            "figure": str(fig_path),
        },
        "full_geophysics_next_step": {
            "magnetic_grid_source": "USGS Magnetic anomaly maps and data for North America: https://mrdata.usgs.gov/magnetic/",
            "gravity_grid_source": "USGS gravity and magnetic geophysical data should be sampled to each grid cell as mean, standard deviation, gradient magnitude, and local anomaly percentile.",
            "company_use": "A company can replace or augment the MRDS-derived geophysical indicators with raster-sampled magnetic/gravity features while keeping the same validation and target-ranking recipe.",
        },
    }
    metrics_path = RESULTS / "paper9_independent_province_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Independent Province Transfer Test

This is the hardest test added so far. The model trains in one gold province and forecasts another.

The main forward-use case is Western_US -> Alaska. This asks whether the recipe learned from Nevada, Arizona, California, and Utah can rank a different gold province.

This is still a screening model. A mining company should use the target list as a first-pass ranking, then check mapped geology, land access, geophysics, assays, claims, and field observations.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "independent_province_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
