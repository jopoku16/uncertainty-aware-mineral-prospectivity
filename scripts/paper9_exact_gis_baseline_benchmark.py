import csv
import gzip
import json
import math
import re
import struct
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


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


def point_in_ring(lat, lon, ring):
    """Ray-casting test on a lon/lat polygon ring; points on the edge count as inside."""
    inside = False
    for (lat1, lon1), (lat2, lon2) in zip(ring, ring[1:] + ring[:1]):
        if (lat1 == lat2 and lon1 == lon2):
            continue
        crosses = (lat1 > lat) != (lat2 > lat)
        if crosses:
            x_at_lat = lon1 + (lat - lat1) * (lon2 - lon1) / (lat2 - lat1)
            if lon <= x_at_lat:
                inside = not inside
    return inside


def point_in_ring_shp(lat, lon, content, point_offset, start, stop):
    """Memory-safe ray casting directly over a shapefile polygon ring."""
    if stop - start < 3:
        return False
    x_prev, y_prev = struct.unpack_from("<2d", content, point_offset + 16 * (stop - 1))
    lat_prev, lon_prev = y_prev, x_prev
    inside = False
    for j in range(start, stop):
        x, y = struct.unpack_from("<2d", content, point_offset + 16 * j)
        lat_now, lon_now = y, x
        if (lat_prev > lat) != (lat_now > lat):
            x_at_lat = lon_prev + (lat - lat_prev) * (lon_now - lon_prev) / (lat_now - lat_prev)
            if lon <= x_at_lat:
                inside = not inside
        lat_prev, lon_prev = lat_now, lon_now
    return inside


def read_sgmc_lithology_polygons(rows, bin_size=1.0):
    """Read SGMC polygons and retain their actual rings for containment, not centroids."""
    points = {cat: [] for cat in LITH_CATEGORIES}
    containment = {cat: np.zeros(len(rows), dtype=np.int8) for cat in LITH_CATEGORIES}
    target_bins = {}
    for i, row in enumerate(rows):
        key = (math.floor(float(row["longitude"]) / bin_size), math.floor(float(row["latitude"]) / bin_size))
        target_bins.setdefault(key, []).append(i)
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
                if scanned % 5000 == 0:
                    print(f"SGMC polygons scanned: {scanned}", flush=True)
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
                num_parts, num_points = struct.unpack("<2i", content[36:44])
                parts = struct.unpack(f"<{num_parts}i", content[44:44 + 4 * num_parts])
                point_offset = 44 + 4 * num_parts
                if num_parts == 0 or num_points < 3:
                    rec_idx += 1
                    continue
                kept_polygons += 1
                for cat in hits:
                    # Keep centroids only for a legacy distance feature. The new category
                    # feature is based on exact point-in-polygon containment below.
                    points[cat].append(((bbox[1] + bbox[3]) / 2.0, (bbox[0] + bbox[2]) / 2.0))
                    counts[cat] += 1
                # Exact point-in-polygon containment. Process each shape immediately
                # so the national geometry never has to live in memory at once.
                candidate_ids = []
                for x in range(math.floor(bbox[0] / bin_size), math.floor(bbox[2] / bin_size) + 1):
                    for y in range(math.floor(bbox[1] / bin_size), math.floor(bbox[3] / bin_size) + 1):
                        candidate_ids.extend(target_bins.get((x, y), []))
                for i in candidate_ids:
                    lat, lon = float(rows[i]["latitude"]), float(rows[i]["longitude"])
                    if not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
                        continue
                    # Even-odd parity respects holes and multipart polygons. Rings
                    # are read directly from bytes to avoid materializing huge maps.
                    is_inside = sum(
                        point_in_ring_shp(lat, lon, content, point_offset, start, parts[p + 1] if p + 1 < len(parts) else num_points)
                        for p, start in enumerate(parts)
                    ) % 2 == 1
                    if is_inside:
                        for cat in hits:
                            containment[cat][i] = 1
                rec_idx += 1
    return points, containment, counts, scanned, kept_polygons


def add_exact_lithology_containment(rows, containment):
    """Attach exact SGMC point-in-polygon flags calculated during shapefile parsing."""
    out = [dict(r) for r in rows]
    for category, flags in containment.items():
        for i, row in enumerate(out):
            row[f"sgmc_contains_{category}"] = int(flags[i])
    return out


def read_fault_traces():
    text = FAULT_GML.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(text)
    ns = {"gml": "http://www.opengis.net/gml"}
    pts = []
    traces = []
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
            traces.append(coords)
            line_count += 1
    return pts, traces, line_count


def _segment_intersects(a, b, c, d):
    """Strict planar segment intersection for local geographic fault fragments."""
    def orient(p, q, r):
        return (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1])
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _segment_crossing(a, b, c, d):
    """Line-line intersection after a strict intersection has been established."""
    x1, y1 = a[1], a[0]
    x2, y2 = b[1], b[0]
    x3, y3 = c[1], c[0]
    x4, y4 = d[1], d[0]
    den = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
    if abs(den) < 1e-12:
        return None
    px = ((x1*y2-y1*x2)*(x3-x4) - (x1-x2)*(x3*y4-y3*x4)) / den
    py = ((x1*y2-y1*x2)*(y3-y4) - (y1-y2)*(x3*y4-y3*x4)) / den
    return py, px


def fault_intersection_candidates(traces, bin_size=0.05):
    """Mapped-trace junction proxy, scalable to the national SGMC geometry.

    A cell is a candidate junction when vertices from at least two distinct mapped
    traces fall in the same roughly 5-km spatial bin. It captures crossings and
    close joins in the public map, but deliberately does not claim to resolve the
    detailed structural geometry that a local company interpretation would use.
    """
    bins = {}
    for trace_id, coords in enumerate(traces):
        # Every fourth vertex retains the trace shape but avoids overweighting
        # very densely digitized lines.
        for lat, lon in coords[::4]:
            key = (math.floor(lon / bin_size), math.floor(lat / bin_size))
            if key not in bins:
                bins[key] = [set(), 0.0, 0.0, 0]
            entry = bins[key]
            if len(entry[0]) < 64:
                entry[0].add(trace_id)
            entry[1] += lat
            entry[2] += lon
            entry[3] += 1
    return [(entry[1] / entry[3], entry[2] / entry[3]) for entry in bins.values() if len(entry[0]) >= 2]


def add_fault_structure_features(rows, fault_points, intersections, bin_size=0.25):
    """Count mapped fault samples and trace crossings within 25 and 50 km."""
    out = [dict(r) for r in rows]

    def build_bins(points):
        bins = {}
        for lat, lon in points:
            bins.setdefault((math.floor(lon / bin_size), math.floor(lat / bin_size)), []).append((lat, lon))
        return bins

    point_bins, crossing_bins = build_bins(fault_points), build_bins(intersections)
    for row in out:
        lat, lon = float(row["latitude"]), float(row["longitude"])
        # 0.6 degrees covers 50 km at these latitudes with a small buffer.
        bx, by = math.floor(lon / bin_size), math.floor(lat / bin_size)
        local_faults, local_crossings = [], []
        for x in range(bx - 3, bx + 4):
            for y in range(by - 3, by + 4):
                local_faults.extend(point_bins.get((x, y), []))
                local_crossings.extend(crossing_bins.get((x, y), []))
        for prefix, points in [("fault_density", local_faults), ("fault_intersection_density", local_crossings)]:
            if points:
                d = haversine_matrix(np.radians(np.array([lat])), np.radians(np.array([lon])), np.radians(np.array([p[0] for p in points])), np.radians(np.array([p[1] for p in points])))[0]
                row[f"sgmc_{prefix}_25km"] = int((d <= 25).sum())
                row[f"sgmc_{prefix}_50km"] = int((d <= 50).sum())
            else:
                row[f"sgmc_{prefix}_25km"] = 0
                row[f"sgmc_{prefix}_50km"] = 0
    return out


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
    lith_points, lith_containment, lith_counts, lith_scanned, lith_kept = read_sgmc_lithology_polygons(rows)
    print("Parsed SGMC polygons and exact containment", flush=True)
    fault_points, fault_traces, fault_lines = read_fault_traces()
    print("Parsed mapped fault traces", flush=True)
    intersections = fault_intersection_candidates(fault_traces)
    print("Computed fault junction proxy", flush=True)
    enhanced = [dict(r) for r in rows]
    for cat, pts in lith_points.items():
        dist = nearest_distance(enhanced, pts)
        for i, row in enumerate(enhanced):
            row[f"distance_to_sgmc_{cat}_km"] = round(float(dist[i]), 4)
    enhanced = add_exact_lithology_containment(enhanced, lith_containment)
    enhanced = add_fault_structure_features(enhanced, fault_points, intersections)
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
        "sgmc_fault_intersection_candidates": len(intersections),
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
            "sgmc_fault_density_25km", "sgmc_fault_density_50km",
            "sgmc_fault_intersection_density_25km", "sgmc_fault_intersection_density_50km",
        ]
    for col in scalar_cols:
        blocks.append(np.array([parse_float(r.get(col), 0.0) for r in rows], dtype=float).reshape(n, 1))
        names.append(col)
    if include_full:
        contain_cols = [c for c in rows[0] if c.startswith("sgmc_contains_")]
        for col in contain_cols:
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


def woe_scores(x_train, y_train, x_test, bins=8):
    """Classical weights-of-evidence prospectivity baseline with quantile bins."""
    total_pos = max(1, int(y_train.sum()))
    total_neg = max(1, int((1 - y_train).sum()))
    score = np.zeros(len(x_test))
    for j in range(x_train.shape[1]):
        edges = np.unique(np.quantile(x_train[:, j], np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        tr_bin = np.clip(np.digitize(x_train[:, j], edges[1:-1]), 0, len(edges) - 2)
        te_bin = np.clip(np.digitize(x_test[:, j], edges[1:-1]), 0, len(edges) - 2)
        pos = np.bincount(tr_bin[y_train == 1], minlength=len(edges) - 1) + 0.5
        neg = np.bincount(tr_bin[y_train == 0], minlength=len(edges) - 1) + 0.5
        woe = np.log((pos / total_pos) / (neg / total_neg))
        score += woe[te_bin]
    return score


def baseline_scores(x, y, train_idx, test_idx, method, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import SplineTransformer
    from xgboost import XGBClassifier
    rng = np.random.default_rng(seed)
    pos = train_idx[y[train_idx] == 1]
    unl = train_idx[y[train_idx] == 0]
    neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
    fit_idx = np.concatenate([pos, neg])
    rng.shuffle(fit_idx)
    x_train, y_train, x_test = x[fit_idx], y[fit_idx], x[test_idx]
    if method == "weights_of_evidence":
        raw = woe_scores(x_train, y_train, x_test)
        return 1 / (1 + np.exp(-np.clip(raw, -35, 35)))
    if method == "maxent_style":
        # A transparent MaxEnt-style presence-background model: regularized
        # logistic regression on smooth feature classes.  This is not the
        # proprietary Java MaxEnt implementation.
        transformer = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        x_train = transformer.fit_transform(x_train)
        x_test = transformer.transform(x_test)
        model = LogisticRegression(C=0.2, max_iter=2500, random_state=seed)
        model.fit(x_train, y_train)
        return model.predict_proba(x_test)[:, 1]
    if method == "logistic_regression":
        model = LogisticRegression(C=0.5, max_iter=2500, random_state=seed)
    elif method == "random_forest":
        model = RandomForestClassifier(n_estimators=350, max_features="sqrt", min_samples_leaf=3, n_jobs=4, random_state=seed)
    elif method == "xgboost":
        model = XGBClassifier(n_estimators=220, max_depth=3, learning_rate=0.04, subsample=0.85, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", n_jobs=4, random_state=seed)
    else:
        raise ValueError(method)
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def bootstrap_metric_ci(labels, scores, metric, seed=2026, repeats=300):
    rng = np.random.default_rng(seed)
    labels, scores = np.asarray(labels), np.asarray(scores)
    out = []
    for _ in range(repeats):
        ind = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[ind])) < 2:
            continue
        value = auc(labels[ind], scores[ind]) if metric == "auc" else top_metrics(labels[ind], scores[ind])["enrichment"]
        if value is not None:
            out.append(value)
    return [float(x) for x in np.quantile(out, [0.025, 0.975])]


def run_established_baselines(rows, x):
    """Leave-one-state-out comparison with transparent and standard ML prospectivity baselines."""
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    methods = ["weights_of_evidence", "maxent_style", "logistic_regression", "random_forest", "xgboost"]
    results = []
    for test_state in STATES:
        train_idx = np.array([i for i, r in enumerate(rows) if r["state"] != test_state])
        test_idx = np.array([i for i, r in enumerate(rows) if r["state"] == test_state])
        for method in methods:
            ensemble = np.vstack([baseline_scores(x, y, train_idx, test_idx, method, 810 + b) for b in range(5)])
            scores = ensemble.mean(axis=0)
            labels = y[test_idx]
            tm = top_metrics(labels, scores)
            auc_ci = bootstrap_metric_ci(labels, scores, "auc", seed=1200 + len(results))
            enrich_ci = bootstrap_metric_ci(labels, scores, "enrichment", seed=2200 + len(results))
            results.append({
                "method": method,
                "test_state": test_state,
                "test_cells": int(len(test_idx)),
                "test_positive_cells": int(labels.sum()),
                "auc": auc(labels, scores),
                "auc_ci_95_low": auc_ci[0],
                "auc_ci_95_high": auc_ci[1],
                "top10_known_positive_rate": tm["known_positive_rate"],
                "top10_enrichment": tm["enrichment"],
                "top10_enrichment_ci_95_low": enrich_ci[0],
                "top10_enrichment_ci_95_high": enrich_ci[1],
            })
    return results


def draw_chart(summary, out):
    import matplotlib.pyplot as plt
    rows = [r for r in summary if r["feature_set"] == "full_mapped_geology_fault_gravity_magnetic"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    states = [r["test_state"] for r in rows]
    axes[0].bar(states, [r["auc"] for r in rows], color="#2166ac")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("AUC")
    axes[1].bar(states, [r["top10_enrichment"] for r in rows], color="#b2182b")
    axes[1].set_title("Top-10% enrichment")
    fig.suptitle("Mapped Geology + Fault + Gravity Stress Test")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def draw_baseline_chart(rows, out):
    import matplotlib.pyplot as plt
    methods = ["weights_of_evidence", "maxent_style", "logistic_regression", "random_forest", "xgboost"]
    labels = {
        "weights_of_evidence": "Weights of evidence",
        "maxent_style": "MaxEnt-style",
        "logistic_regression": "Logistic regression",
        "random_forest": "Random forest",
        "xgboost": "XGBoost",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(STATES))
    width = 0.16
    for j, method in enumerate(methods):
        vals = [next(r for r in rows if r["test_state"] == state and r["method"] == method)["auc"] for state in STATES]
        axes[0].bar(x + (j - (len(methods) - 1) / 2) * width, vals, width, label=labels[method])
        enrich = [next(r for r in rows if r["test_state"] == state and r["method"] == method)["top10_enrichment"] for state in STATES]
        axes[1].bar(x + (j - (len(methods) - 1) / 2) * width, enrich, width, label=labels[method])
    for ax, title in zip(axes, ["AUC", "Top-10% enrichment"]):
        ax.set_xticks(x, STATES)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0.5, 1.0)
    axes[1].legend(fontsize=8)
    fig.suptitle("Independent Geographic Holdout: Established Prospectivity Baselines")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    grid_path = PROCESSED / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
    if "--baselines-from-existing" in sys.argv:
        enhanced = read_csv(grid_path)
        exact = any(name.startswith("sgmc_contains_") for name in enhanced[0])
        source = {
            "mode": "completed exact SGMC feature table" if exact else "existing representative-point feature table",
            "note": (
                "Exact point-in-polygon containment and mapped-fault density were computed before this comparison."
                if exact else
                "Used only to produce the established-baseline comparison while exact SGMC geometry is processing."
            ),
        }
        print(f"Loaded {len(enhanced)} existing GIS feature rows", flush=True)
    else:
        rows = read_csv(INPUT_GRID)
        print(f"Loaded {len(rows)} grid cells", flush=True)
        enhanced, source = add_spatial_layers(rows)
        print("Built exact GIS and fault-structure features", flush=True)
        write_csv(grid_path, enhanced)
    if "--features-only" in sys.argv:
        print(f"Saved exact GIS feature table: {grid_path}", flush=True)
        return
    x_prior, prior_names = feature_matrix(enhanced, include_full=False)
    x_full, full_names = feature_matrix(enhanced, include_full=True)
    print(f"Prepared {len(full_names)} full features", flush=True)
    summary = run_transfer(enhanced, x_prior, "geology_plus_magnetic_baseline") + run_transfer(enhanced, x_full, "full_mapped_geology_fault_gravity_magnetic")
    print("Completed custom-model geographic transfer", flush=True)
    baseline_summary = run_established_baselines(enhanced, x_full)
    print("Completed established baseline comparison", flush=True)
    summary_path = RESULTS / "paper9_full_geology_fault_gravity_transfer_summary.csv"
    write_csv(summary_path, summary)
    baseline_path = RESULTS / "paper9_established_baseline_comparison.csv"
    write_csv(baseline_path, baseline_summary)
    fig_path = FIGURES / "paper9_full_geology_fault_gravity_transfer_benchmark.pdf"
    draw_chart(summary, fig_path)
    baseline_fig_path = FIGURES / "paper9_established_baseline_comparison.pdf"
    draw_baseline_chart(baseline_summary, baseline_fig_path)
    metrics = {
        "purpose": "Add mapped SGMC lithology polygons, mapped SGMC fault traces, and USGS gravity grid features to the western-state transfer benchmark.",
        "warning": "Lithology containment uses exact ray-casting against SGMC polygon rings. Fault density uses sampled fault vertices and segment midpoints, and intersection density is a reproducible crossing proxy from locally bucketed trace segments. These are public-data research features, not a substitute for specialist structural interpretation or field validation.",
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
            "baseline_summary": str(baseline_path),
            "baseline_figure": str(baseline_fig_path),
        },
    }
    metrics_path = RESULTS / "paper9_full_geology_fault_gravity_transfer_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    note = f"""# Full Geology, Fault, and Gravity Transfer Benchmark

This benchmark adds three hard public geoscience layers:

- SGMC mapped lithology polygon containment, using exact point-in-ring checks.
- SGMC mapped fault traces, density, and reproducible trace-crossing proxies.
- USGS gravity anomaly grid features.
- Standard prospectivity baselines: weights of evidence, a transparent MaxEnt-style feature-class model, logistic regression, random forest, and XGBoost.

It is a public-data stress test. Exact polygon containment is now used. A company should still replace the simplified regional fault-intersection proxy with a local structural interpretation and field validation workflow.

```json
{json.dumps(metrics, indent=2)}
```
"""
    (NOTES / "full_geology_fault_gravity_transfer_benchmark.md").write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
