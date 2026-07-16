"""Blind deposit-model-specific transfer: western MRDS porphyry-Au to BC MINFILE.

Source positives are western-U.S. MRDS Au records carrying an explicit
``porphyry`` description. Test positives are independent BC Geological Survey
MINFILE records carrying formal porphyry-Au deposit-type codes L02, L03, or L04.
No BC target label is used when fitting either model or building BC context.
"""

import csv
import json
import math
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


# Resolve the repository root so the audit runs after a normal clone.
PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"
MRDS_ZIP = RAW / "mrds_flat_csv.zip"
MINFILE_CACHE = RAW / "bc_minfile_occurrences_typed_geojson.json"
MINFILE_QUERY = "https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/bcgw_pub_whse_mineral_tenure/MapServer/61/query"

WEST_STATES = {"Nevada", "Arizona", "California", "Utah"}
WEST_BOX = {"lat": (31.0, 42.5), "lon": (-124.8, -109.0)}
BC_BOX = {"lat": (48.5, 60.5), "lon": (-139.5, -114.0)}
GRID_STEP = 0.50
POSITIVE_RADIUS_KM = 20.0
RADII = (10.0, 25.0, 50.0, 100.0, 200.0)
PORPHYRY_CODES = {"L02", "L03", "L04"}
GROUPS = {
    "all_nongold": (),
    "copper": ("copper", "cu"),
    "silver": ("silver", "ag"),
    "lead_zinc": ("lead", "zinc", "pb", "zn"),
    "moly_tungsten": ("molybdenum", "molybdenite", "mo", "tungsten", "wolfram", "w"),
    "uranium": ("uranium", "u"),
    "nickel_cobalt": ("nickel", "cobalt", "ni", "co"),
    "tin": ("tin", "sn"),
}


def haversine(lat, lon, points, chunk=2500):
    if not points:
        return np.full(len(lat), 9999.0)
    points = np.asarray(points, dtype=float)
    lat, lon = np.radians(np.asarray(lat)), np.radians(np.asarray(lon))
    output = np.full(len(lat), np.inf)
    for start in range(0, len(points), chunk):
        part = points[start:start + chunk]
        plat, plon = np.radians(part[:, 0]), np.radians(part[:, 1])
        a = np.sin((plat[None, :] - lat[:, None]) / 2.0) ** 2
        a += np.cos(lat)[:, None] * np.cos(plat)[None, :] * np.sin((plon[None, :] - lon[:, None]) / 2.0) ** 2
        output = np.minimum(output, (6371.0088 * 2.0 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))).min(axis=1))
    return output


def contains_term(text, terms):
    text = f" {str(text or '').lower()} "
    return any(re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text) for term in terms)


def is_gold_mrds(row):
    commodities = " ".join(str(row.get(key, "") or "") for key in ("commod1", "commod2", "commod3")).lower()
    return "gold" in commodities


def group_hits(text):
    hits = []
    for name, terms in GROUPS.items():
        if name == "all_nongold" or contains_term(text, terms):
            hits.append(name)
    return hits


def fetch_typed_minfile():
    if MINFILE_CACHE.exists():
        return json.loads(MINFILE_CACHE.read_text(encoding="utf-8"))
    fields = [
        "MINFILE_NUMBER", "COMMODITY_CODE1", "COMMODITY_CODE2", "COMMODITY_CODE3", "COMMODITY_CODE4",
        "COMMODITY_CODE5", "COMMODITY_CODE6", "COMMODITY_CODE7", "COMMODITY_CODE8",
        "DEPOSIT_TYPE_CODE1", "DEPOSIT_TYPE_CODE2", "DEPOSIT_TYPE_DESCRIPTION1", "DEPOSIT_TYPE_DESCRIPTION2",
    ]
    features, offset = [], 0
    while True:
        params = {
            "where": "1=1", "outFields": ",".join(fields), "returnGeometry": "true", "outSR": "4326",
            "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000,
        }
        with urllib.request.urlopen(MINFILE_QUERY + "?" + urllib.parse.urlencode(params), timeout=120) as response:
            payload = json.load(response)
        batch = payload.get("features", [])
        if not batch:
            break
        features.extend(batch)
        offset += len(batch)
        if len(batch) < 1000:
            break
    result = {"type": "FeatureCollection", "features": features}
    MINFILE_CACHE.write_text(json.dumps(result), encoding="utf-8")
    return result


def read_western_mrds():
    positives, context = [], {name: [] for name in GROUPS}
    fields = ("dep_type", "model", "ore_ctrl", "alteration", "hrock_type", "arock_type", "structure")
    with zipfile.ZipFile(MRDS_ZIP) as archive, archive.open("mrds.csv") as raw:
        for row in csv.DictReader(line.decode("utf-8", errors="replace") for line in raw):
            try:
                lat, lon = float(row.get("latitude", "")), float(row.get("longitude", ""))
            except (TypeError, ValueError):
                continue
            if row.get("state", "").strip() not in WEST_STATES or not (WEST_BOX["lat"][0] <= lat <= WEST_BOX["lat"][1] and WEST_BOX["lon"][0] <= lon <= WEST_BOX["lon"][1]):
                continue
            if is_gold_mrds(row):
                descriptor = " ".join(str(row.get(key, "") or "") for key in fields).lower()
                if "porphyry" in descriptor:
                    positives.append((lat, lon))
                continue  # Every gold record is excluded from predictor context.
            descriptor = " ".join(str(row.get(key, "") or "") for key in row)
            for group in group_hits(descriptor):
                context[group].append((lat, lon))
    return positives, context


def is_bc_gold(attrs):
    return any(str(attrs.get(f"COMMODITY_CODE{i}", "") or "").strip().upper() == "AU" for i in range(1, 9))


def is_bc_porphyry_au(attrs):
    codes = {str(attrs.get(f"DEPOSIT_TYPE_CODE{i}", "") or "").strip().upper() for i in (1, 2)}
    return is_bc_gold(attrs) and bool(codes & PORPHYRY_CODES)


def read_bc_minfile(payload):
    positives, context = [], {name: [] for name in GROUPS}
    all_bc, typed_bc = 0, 0
    for feature in payload.get("features", []):
        geometry, attrs = feature.get("geometry") or {}, feature.get("properties") or {}
        coords = geometry.get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if not (BC_BOX["lat"][0] <= lat <= BC_BOX["lat"][1] and BC_BOX["lon"][0] <= lon <= BC_BOX["lon"][1]):
            continue
        all_bc += 1
        if is_bc_porphyry_au(attrs):
            positives.append((lat, lon)); typed_bc += 1
            continue
        if is_bc_gold(attrs):
            continue  # Exclude all Au-labelled MINFILE records from context.
        codes = " ".join(str(attrs.get(f"COMMODITY_CODE{i}", "") or "") for i in range(1, 9))
        for group in group_hits(codes):
            context[group].append((lat, lon))
    return positives, context, all_bc, typed_bc


def build_grid(box, positives, context, province):
    lats = np.arange(box["lat"][0], box["lat"][1] + 1e-9, GRID_STEP)
    lons = np.arange(box["lon"][0], box["lon"][1] + 1e-9, GRID_STEP)
    pairs = [(float(lat), float(lon)) for lat in lats for lon in lons]
    lat, lon = np.array([x[0] for x in pairs]), np.array([x[1] for x in pairs])
    target_distance = haversine(lat, lon, positives)
    distances = {name: haversine(lat, lon, values) for name, values in context.items()}
    rows = []
    for i, (y, x) in enumerate(pairs):
        row = {"province": province, "latitude": y, "longitude": x, "known_positive": int(target_distance[i] <= POSITIVE_RADIUS_KM), "target_distance_km": float(target_distance[i])}
        row.update({f"distance_to_{name}_km": float(values[i]) for name, values in distances.items()})
        rows.append(row)
    return rows


def feature_matrix(train_rows, test_rows):
    rows = train_rows + test_rows
    cols = [name for name in rows[0] if name.startswith("distance_to_")]
    blocks = []
    for col in cols:
        value = np.array([row[col] for row in rows])
        for radius in RADII:
            blocks.append(np.exp(-value / radius).reshape(-1, 1))
        blocks.append((1.0 / (1.0 + value)).reshape(-1, 1))
    x = np.hstack(blocks)
    mean, sd = x[:len(train_rows)].mean(axis=0), x[:len(train_rows)].std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mean) / sd, cols


def auc(labels, score):
    labels, score = np.asarray(labels, dtype=int), np.asarray(score, dtype=float)
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):
        tied = np.where(score == value)[0]
        if len(tied) > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_enrichment(labels, score, fraction=0.10):
    labels, score = np.asarray(labels), np.asarray(score)
    k = max(1, int(round(len(labels) * fraction)))
    top = np.argsort(score)[::-1][:k]
    return float(labels[top].mean() / labels.mean()), int(labels[top].sum()), k


def bootstrap(labels, score, seed=20260716, repeats=600):
    rng, labels, score = np.random.default_rng(seed), np.asarray(labels), np.asarray(score)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    aucs, enrichments = [], []
    for _ in range(repeats):
        ids = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        aucs.append(auc(labels[ids], score[ids])); enrichments.append(top_enrichment(labels[ids], score[ids])[0])
    return [float(x) for x in np.quantile(aucs, [0.025, 0.975])], [float(x) for x in np.quantile(enrichments, [0.025, 0.975])]


def train_logistic(x, y, epochs=600, learning_rate=0.05, l2=0.04):
    xb = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(xb.shape[1], dtype=float)
    penalty = np.ones_like(weights); penalty[0] = 0.0
    for _ in range(epochs):
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(xb @ weights, -35, 35)))
        gradient = xb.T @ (probabilities - y) / len(y) + l2 * penalty * weights
        weights -= learning_rate * gradient
    return weights


def predict_logistic(weights, x):
    xb = np.column_stack([np.ones(len(x)), x])
    return 1.0 / (1.0 + np.exp(-np.clip(xb @ weights, -35, 35)))


def fit_predict(x, labels, train_count, baseline=False, seed=20260716):
    rng = np.random.default_rng(seed)
    train = np.arange(train_count); test = np.arange(train_count, len(labels))
    pos, unl = train[labels[train] == 1], train[labels[train] == 0]
    predictions = []
    feature_ids = np.arange(0, x.shape[1], len(RADII) + 1) if baseline else np.arange(x.shape[1])
    for _ in range(30):
        sampled = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, sampled]); rng.shuffle(fit)
        weights = train_logistic(x[fit][:, feature_ids], labels[fit], l2=0.08 if baseline else 0.04)
        predictions.append(predict_logistic(weights, x[test][:, feature_ids]))
    return np.mean(predictions, axis=0)


def make_figure(rows, path):
    c = canvas.Canvas(str(path), pagesize=(520, 300))
    c.setTitle("Blind western-US to BC porphyry-Au audit")
    c.setFont("Helvetica-Bold", 14); c.drawCentredString(260, 270, "Blind western-US to BC porphyry-Au audit")
    c.setFont("Helvetica", 8.5); c.drawCentredString(260, 253, "BC Geological Survey MINFILE deposit-type labels; no BC labels used for fitting")
    x0, y0, w, h = 75, 75, 380, 150
    c.line(x0, y0, x0, y0 + h); c.line(x0, y0, x0 + w, y0)
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = y0 + (tick - 0.45) / 0.55 * h
        c.setStrokeColor(HexColor("#dddddd")); c.line(x0, y, x0 + w, y)
        c.setFillColor(HexColor("#333333")); c.setFont("Helvetica", 8); c.drawRightString(x0 - 6, y - 3, f"{tick:.1f}")
    for i, (row, color, label) in enumerate(zip(rows, ("#8c6d31", "#1b9e77"), ("Single-scale baseline", "NGETF multi-scale"))):
        value, low, high = float(row["auc"]), float(row["auc_ci_low"]), float(row["auc_ci_high"])
        x, bar_w = x0 + 70 + i * 150, 82
        bar_h = (value - 0.45) / 0.55 * h
        c.setFillColor(HexColor(color)); c.rect(x, y0, bar_w, max(0, bar_h), fill=1, stroke=0)
        yl, yh = y0 + (low - 0.45) / 0.55 * h, y0 + (high - 0.45) / 0.55 * h
        c.setStrokeColor(HexColor("#222222")); c.line(x + bar_w / 2, yl, x + bar_w / 2, yh); c.line(x + bar_w / 2 - 4, yl, x + bar_w / 2 + 4, yl); c.line(x + bar_w / 2 - 4, yh, x + bar_w / 2 + 4, yh)
        c.setFillColor(HexColor("#222222")); c.setFont("Helvetica-Bold", 9); c.drawCentredString(x + bar_w / 2, y0 + bar_h + 8, f"{value:.3f}")
        c.setFont("Helvetica", 8); c.drawCentredString(x + bar_w / 2, y0 - 15, label)
    c.setFont("Helvetica", 8); c.drawString(16, 20, "Porphyry-Au test labels: formal MINFILE L02/L03/L04 codes; 95% stratified bootstrap intervals.")
    c.save()


def main():
    for folder in (RESULTS, FIGURES, NOTES, RAW):
        folder.mkdir(parents=True, exist_ok=True)
    western_positive, western_context = read_western_mrds()
    payload = fetch_typed_minfile()
    bc_positive, bc_context, bc_feature_count, typed_record_count = read_bc_minfile(payload)
    source_rows = build_grid(WEST_BOX, western_positive, western_context, "western_us_mrds_porphyry_au")
    test_rows = build_grid(BC_BOX, bc_positive, bc_context, "bc_minfile_porphyry_au")
    x, context_groups = feature_matrix(source_rows, test_rows)
    labels = np.array([row["known_positive"] for row in source_rows + test_rows], dtype=int)
    test_y = labels[len(source_rows):]
    if labels[:len(source_rows)].sum() < 5 or test_y.sum() < 5:
        raise RuntimeError("Too few positive grid cells for the pre-specified blind audit.")
    results = []
    for name, baseline in (("single_scale_context_baseline", True), ("ngetf_multiscale_pu", False)):
        score = fit_predict(x, labels, len(source_rows), baseline=baseline, seed=20260716 + int(baseline))
        auc_ci, enrichment_ci = bootstrap(test_y, score, seed=20260740 + int(baseline))
        enrichment, hits, top_cells = top_enrichment(test_y, score)
        results.append({
            "method": name, "test_cells": int(len(test_y)), "test_positive_cells": int(test_y.sum()),
            "auc": round(auc(test_y, score), 4), "auc_ci_low": round(auc_ci[0], 4), "auc_ci_high": round(auc_ci[1], 4),
            "top10_cells": top_cells, "top10_positive_cells": hits, "top10_enrichment": round(enrichment, 3),
            "top10_enrichment_ci_low": round(enrichment_ci[0], 3), "top10_enrichment_ci_high": round(enrichment_ci[1], 3),
        })
    output = RESULTS / "paper9_bc_minfile_porphyry_au_blind_audit.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    metadata = {
        "protocol": "Blind western-U.S. MRDS porphyry-Au to independent BC MINFILE porphyry-Au transfer",
        "source_label": "MRDS gold commodity plus explicit porphyry descriptor in western U.S.",
        "test_label": "BC Geological Survey MINFILE gold commodity plus formal deposit type L02, L03, or L04",
        "minfile_service": MINFILE_QUERY, "minfile_features_downloaded": len(payload.get("features", [])),
        "bc_features_in_bbox": bc_feature_count, "bc_typed_porphyry_au_records": typed_record_count,
        "western_mrds_porphyry_au_records": len(western_positive),
        "source_grid_cells": len(source_rows), "source_positive_cells": int(labels[:len(source_rows)].sum()),
        "bc_grid_cells": len(test_rows), "bc_positive_cells": int(test_y.sum()),
        "positive_radius_km": POSITIVE_RADIUS_KM, "context_groups": context_groups,
        "predictor_exclusions": "All Au records are excluded from source and BC context. BC test labels are not used in fitting.",
        "results": results,
    }
    (RESULTS / "paper9_bc_minfile_porphyry_au_blind_audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (NOTES / "bc_minfile_porphyry_au_blind_audit.md").write_text(
        "# Blind western-US to BC porphyry-Au audit\n\n"
        "This locked audit trains only on western-U.S. MRDS gold records carrying an explicit porphyry descriptor. It evaluates only on independent BC Geological Survey MINFILE records that contain Au and formal porphyry-related codes L02, L03, or L04. All Au records are excluded from source and BC context features, and BC test labels are never used in fitting. The result is an occurrence-prioritization result, not a drill target, economic-resource estimate, or field validation.\n",
        encoding="utf-8",
    )
    make_figure(results, FIGURES / "paper9_bc_minfile_porphyry_au_blind_audit.pdf")
    print(json.dumps(metadata, indent=2)); print(results)


if __name__ == "__main__":
    main()
