"""Independent British Columbia validation using the official BC MINFILE API.

The model is trained with western-US MRDS gold labels and non-gold context.
British Columbia is scored with a separate catalogue: the BC Geological Survey
MINFILE service.  Gold-bearing MINFILE records define evaluation labels and
are removed from the MINFILE context features before prediction.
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
from sklearn.linear_model import LogisticRegression


PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
MRDS_ZIP = RAW / "mrds_flat_csv.zip"
MINFILE_CACHE = RAW / "bc_minfile_occurrences_geojson.json"
MINFILE_QUERY = (
    "https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/"
    "bcgw_pub_whse_mineral_tenure/MapServer/61/query"
)

WEST = {"lat": (31.0, 42.5), "lon": (-124.8, -109.0), "states": {"Nevada", "Arizona", "California", "Utah"}}
BC = {"lat": (48.5, 60.5), "lon": (-139.5, -114.0)}
GRID_STEP = 0.50
POSITIVE_RADIUS_KM = 20.0
RADII = [10, 25, 50, 100, 200]
GROUPS = {
    "all_nongold": [],
    "copper": ["copper", "cu"],
    "silver": ["silver", "ag"],
    "lead_zinc": ["lead", "zinc", "pb", "zn"],
    "moly_tungsten": ["molybdenum", "molybdenite", "mo", "tungsten", "wolfram", "w"],
    "uranium": ["uranium", "u"],
    "nickel_cobalt": ["nickel", "cobalt", "ni", "co"],
    "tin": ["tin", "sn"],
}
TEXT_FIELDS = ["commod1", "commod2", "commod3", "ore", "gangue", "other_matl", "dep_type", "model", "discr"]


def haversine(lat, lon, points, chunk=3000):
    if not points:
        return np.full(len(lat), 9999.0)
    pts = np.asarray(points, dtype=float)
    glat, glon = np.radians(np.asarray(lat)), np.radians(np.asarray(lon))
    best = np.full(len(glat), np.inf)
    for start in range(0, len(pts), chunk):
        p = pts[start:start + chunk]
        plat, plon = np.radians(p[:, 0]), np.radians(p[:, 1])
        h = np.sin((plat[None, :] - glat[:, None]) / 2) ** 2
        h += np.cos(glat)[:, None] * np.cos(plat)[None, :] * np.sin((plon[None, :] - glon[:, None]) / 2) ** 2
        best = np.minimum(best, (6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))).min(axis=1))
    return best


def has_term(text, terms):
    text = f" {text.lower()} "
    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)


def is_gold(text):
    return has_term(text, ["gold", "au"])


def group_hits(text):
    hits = []
    for name, terms in GROUPS.items():
        if name == "all_nongold" or has_term(text, terms):
            hits.append(name)
    return hits


def fetch_minfile():
    if MINFILE_CACHE.exists():
        return json.loads(MINFILE_CACHE.read_text(encoding="utf-8"))
    fields = ["MINFILE_NUMBER", "COMMODITY_CODE1", "COMMODITY_CODE2", "COMMODITY_CODE3", "COMMODITY_CODE4", "COMMODITY_CODE5", "COMMODITY_CODE6", "COMMODITY_CODE7", "COMMODITY_CODE8"]
    features, offset = [], 0
    while True:
        params = {
            "where": "1=1", "outFields": ",".join(fields), "returnGeometry": "true",
            "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000,
        }
        url = MINFILE_QUERY + "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=90) as response:
            page = json.load(response)
        batch = page.get("features", [])
        if not batch:
            break
        features.extend(batch)
        offset += len(batch)
        if len(batch) < 1000:
            break
    payload = {"type": "FeatureCollection", "features": features}
    MINFILE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    MINFILE_CACHE.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def read_western_mrds():
    gold = []
    context = {name: [] for name in GROUPS}
    with zipfile.ZipFile(MRDS_ZIP) as zf, zf.open("mrds.csv") as raw:
        for row in csv.DictReader((line.decode("utf-8", errors="replace") for line in raw)):
            try:
                lat, lon = float(row.get("latitude", "")), float(row.get("longitude", ""))
            except (TypeError, ValueError):
                continue
            if not (WEST["lat"][0] <= lat <= WEST["lat"][1] and WEST["lon"][0] <= lon <= WEST["lon"][1] and row.get("state", "").strip() in WEST["states"]):
                continue
            text = " ".join(str(v or "") for v in row.values())
            if is_gold(text):
                gold.append((lat, lon))
                continue
            compact = " ".join(str(row.get(f, "")) for f in TEXT_FIELDS)
            for group in group_hits(compact):
                context[group].append((lat, lon))
    return gold, context


def read_bc_minfile():
    gold = []
    context = {name: [] for name in GROUPS}
    all_features = fetch_minfile()["features"]
    for feature in all_features:
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if not (BC["lat"][0] <= lat <= BC["lat"][1] and BC["lon"][0] <= lon <= BC["lon"][1]):
            continue
        attrs = feature.get("properties") or {}
        codes = " ".join(str(attrs.get(f"COMMODITY_CODE{i}", "") or "") for i in range(1, 9))
        if has_term(codes, ["au"]):
            gold.append((lat, lon))
            continue
        for group in group_hits(codes):
            context[group].append((lat, lon))
    return gold, context, len(all_features)


def make_grid(name, box, gold, context):
    lats = np.arange(box["lat"][0], box["lat"][1] + 1e-9, GRID_STEP)
    lons = np.arange(box["lon"][0], box["lon"][1] + 1e-9, GRID_STEP)
    coords = [(float(lat), float(lon)) for lat in lats for lon in lons]
    glat, glon = np.array([x[0] for x in coords]), np.array([x[1] for x in coords])
    gold_dist = haversine(glat, glon, gold)
    values = {f"distance_to_{g}_km": haversine(glat, glon, pts) for g, pts in context.items()}
    rows = []
    for i, (lat, lon) in enumerate(coords):
        row = {"province": name, "latitude": lat, "longitude": lon, "known_gold_positive": int(gold_dist[i] <= POSITIVE_RADIUS_KM), "distance_to_gold_km": float(gold_dist[i])}
        row.update({key: float(value[i]) for key, value in values.items()})
        rows.append(row)
    return rows


def feature_map(rows, scaler_rows):
    cols = [name for name in rows[0] if name.startswith("distance_to_") and name != "distance_to_gold_km"]
    blocks, names = [], []
    for col in cols:
        dist = np.array([row[col] for row in rows], dtype=float)
        for radius in RADII:
            blocks.append(np.exp(-dist / radius).reshape(-1, 1)); names.append(f"{col}_kernel_{radius}")
        blocks.append((1 / (1 + dist)).reshape(-1, 1)); names.append(f"{col}_inverse")
    x = np.hstack(blocks)
    n_train = len(scaler_rows)
    mu, sd = x[:n_train].mean(axis=0), x[:n_train].std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, cols


def auc(y, score):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    pos, neg = int(y.sum()), len(y) - int(y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=float)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def bootstrap_auc(y, score, seed=20260713, repeats=400):
    rng, output = np.random.default_rng(seed), []
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(np.asarray(y)[idx])) == 2:
            output.append(auc(np.asarray(y)[idx], np.asarray(score)[idx]))
    return [float(x) for x in np.quantile(output, [0.025, 0.975])]


def top_enrichment(y, score, fraction=0.10):
    y, score = np.asarray(y), np.asarray(score)
    top = np.argsort(score)[::-1][:max(1, round(len(y) * fraction))]
    return float(y[top].mean() / y.mean()), int(y[top].sum()), int(len(top))


def run_model(x, y, train_idx, test_idx, mode, seed=20260713):
    rng = np.random.default_rng(seed)
    pos = train_idx[y[train_idx] == 1]
    background = train_idx[y[train_idx] == 0]
    draws = []
    for _ in range(20):
        neg = rng.choice(background, size=min(len(pos), len(background)), replace=False)
        fit = np.concatenate([pos, neg]); rng.shuffle(fit)
        features = x if mode == "ngetf" else np.column_stack([x[:, j] for j in range(0, x.shape[1], 6)])
        model = LogisticRegression(C=0.5 if mode == "ngetf" else 0.2, max_iter=3000, random_state=int(rng.integers(1_000_000)))
        model.fit(features[fit], y[fit])
        draws.append(model.predict_proba(features[test_idx])[:, 1])
    return np.mean(draws, axis=0)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True); PROCESSED.mkdir(parents=True, exist_ok=True)
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, minfile_total = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", WEST, west_gold, west_context)
    bc_rows = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    rows = west_rows + bc_rows
    x, feature_columns = feature_map(rows, west_rows)
    y = np.array([int(row["known_gold_positive"]) for row in rows])
    train_idx = np.arange(len(west_rows)); test_idx = np.arange(len(west_rows), len(rows))
    print(json.dumps({
        "western_mrds_gold_points": len(west_gold),
        "bc_minfile_gold_points": len(bc_gold),
        "western_grid_positive_cells": int(y[train_idx].sum()),
        "bc_grid_positive_cells": int(y[test_idx].sum()),
        "western_grid_cells": len(train_idx),
        "bc_grid_cells": len(test_idx),
    }), flush=True)
    if y[train_idx].sum() == 0 or y[test_idx].sum() == 0:
        raise RuntimeError("The external-validation grid has no known-positive cells in a required split.")
    results = []
    for mode, label in [("ngetf", "NGETF multi-scale PU logistic"), ("maxent", "MaxEnt-style presence-background logistic")]:
        score = run_model(x, y, train_idx, test_idx, mode)
        test_y = y[test_idx]
        enrich, hits, k = top_enrichment(test_y, score)
        ci = bootstrap_auc(test_y, score, seed=20260713 + len(results))
        results.append({"method": label, "train_labels": "MRDS western US gold occurrences", "test_labels": "BC Geological Survey MINFILE gold commodity records", "test_cells": int(len(test_y)), "test_positive_cells": int(test_y.sum()), "auc": auc(test_y, score), "auc_ci_95_low": ci[0], "auc_ci_95_high": ci[1], "top10_cells": k, "top10_gold_positive_cells": hits, "top10_enrichment": enrich})
    out = RESULTS / "paper9_bc_minfile_independent_gold_validation.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    metadata = {"source": "BC Geological Survey MINFILE MapServer layer 61", "source_url": MINFILE_QUERY, "minfile_features_downloaded": minfile_total, "minfile_gold_points_in_test_bbox": len(bc_gold), "mrds_gold_points_in_train_bbox": len(west_gold), "mrds_non_gold_context_counts": {k: len(v) for k, v in west_context.items()}, "minfile_non_gold_context_counts": {k: len(v) for k, v in bc_context.items()}, "grid_step_degrees": GRID_STEP, "positive_radius_km": POSITIVE_RADIUS_KM, "feature_columns": feature_columns, "results": results, "scope": "Independent catalogue and province validation. MINFILE gold records are never used as feature context."}
    (RESULTS / "paper9_bc_minfile_independent_gold_validation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
