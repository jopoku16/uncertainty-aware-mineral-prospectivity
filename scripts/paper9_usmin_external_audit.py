"""External USMIN corroboration audit for the Nevada geographic holdout.

USMIN is a USGS mine/prospect feature inventory, separate from MRDS.  Its
points are not used to fit NGETF.  This script asks a narrow question: do the
highest NGETF-ranked Nevada cells, predicted from the other western states,
lie disproportionately close to independently mapped USMIN mining features?
It is corroboration of target prioritization, not a gold-discovery claim.
"""

import csv
import math
import struct
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys_path = ROOT / "scripts"
import sys
sys.path.insert(0, str(sys_path))

from paper9_exact_gis_baseline_benchmark import feature_matrix, fit_pu, read_csv

RAW = ROOT / "data" / "raw"
GRID = ROOT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
OUT = ROOT / "results" / "paper9_usmin_nevada_external_audit.csv"


def read_usmin_points(path):
    """Read WGS84 point records directly from the public USMIN shapefile zip."""
    points = []
    with zipfile.ZipFile(path) as zf, zf.open("NV-point.shp") as f:
        header = f.read(100)
        if len(header) != 100 or struct.unpack("<i", header[32:36])[0] != 1:
            raise RuntimeError("Expected a WGS84 point shapefile in the USMIN archive.")
        while True:
            record_header = f.read(8)
            if not record_header:
                break
            if len(record_header) != 8:
                raise RuntimeError("Truncated USMIN shapefile record header.")
            _, words = struct.unpack(">2i", record_header)
            payload = f.read(words * 2)
            if len(payload) < 20 or struct.unpack("<i", payload[:4])[0] != 1:
                continue
            lon, lat = struct.unpack("<2d", payload[4:20])
            if math.isfinite(lat) and math.isfinite(lon):
                points.append((lat, lon))
    return np.asarray(points, dtype=float)


def haversine_km(lat, lon, points, chunk=12000):
    lat0, lon0 = np.radians([lat, lon])
    best = np.inf
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        plat, plon = np.radians(block[:, 0]), np.radians(block[:, 1])
        h = np.sin((plat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(plat) * np.sin((plon - lon0) / 2) ** 2
        best = min(best, float((6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))).min()))
    return best


def main():
    rows = read_csv(GRID)
    x, _ = feature_matrix(rows, include_full=True)
    prediction, _ = fit_pu(rows, x, ["Arizona", "California", "Utah"], seed=818)
    nv_idx = [i for i, row in enumerate(rows) if row["state"] == "Nevada"]
    usmin = read_usmin_points(RAW / "usmin_nevada_shapefile.zip")

    audit_rows = []
    for i in nv_idx:
        row = rows[i]
        audit_rows.append({
            "grid_id": row["grid_id"],
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "ngetf_score": float(prediction[i]),
            "distance_to_nearest_usmin_feature_km": haversine_km(float(row["latitude"]), float(row["longitude"]), usmin),
        })
    audit_rows.sort(key=lambda r: r["ngetf_score"], reverse=True)

    distances = np.array([r["distance_to_nearest_usmin_feature_km"] for r in audit_rows])
    output = []
    for fraction in [0.05, 0.10, 0.20]:
        k = max(1, round(len(audit_rows) * fraction))
        top = distances[:k]
        for radius in [5, 10, 25]:
            top_rate = float((top <= radius).mean())
            all_rate = float((distances <= radius).mean())
            output.append({
                "external_source": "USGS USMIN Nevada point features",
                "holdout": "Nevada; model fit on Arizona, California, and Utah only",
                "ngetf_rank_fraction": fraction,
                "cells_in_ranked_subset": k,
                "distance_radius_km": radius,
                "usmin_feature_rate_ranked_subset": top_rate,
                "usmin_feature_rate_all_nevada_cells": all_rate,
                "enrichment_vs_all_nevada_cells": top_rate / all_rate if all_rate else None,
                "median_distance_ranked_subset_km": float(np.median(top)),
                "median_distance_all_nevada_cells_km": float(np.median(distances)),
                "usmin_points_in_archive": int(len(usmin)),
                "interpretation": "External corroboration only: USMIN points are mapped mine/prospect features, not a gold-only discovery label.",
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"USMIN points: {len(usmin)}")
    print(f"Wrote {OUT}")
    for row in output:
        if row["ngetf_rank_fraction"] == 0.10 and row["distance_radius_km"] == 10:
            print(row)


if __name__ == "__main__":
    main()
