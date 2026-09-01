"""Can survey effort be separated from mineral-system context?

The previous control showed that proximity to the nearest non-gold *critical
mineral* record recovers most of the model's discrimination. That test cannot say
whether the signal is a real mineral-system footprint or a record of where people
have surveyed, because critical-mineral occurrences are both.

This test separates them. Every non-gold MRDS record in the four states is split
into two disjoint sets:

  CRITICAL      the nine commodity groups the transfer field is built from
                (copper, lithium, nickel, cobalt, rare earth, uranium,
                manganese, tungsten, molybdenum). Plausibly co-genetic with gold.

  NON-CRITICAL  every other non-gold record: sand, gravel, stone, clay,
                limestone, gypsum and the rest. These mark where someone
                surveyed and filed a record. They carry no mineral-system
                argument for gold.

If distance to the nearest gravel pit predicts gold about as well as distance to
the nearest copper occurrence, the mineral-system framing does not survive, and
the signal should be described as survey effort. If the critical set is clearly
better, the framing holds.

A density layer (record counts within fixed radii) is also built, because counts
measure how much surveying happened rather than merely whether one record exists.
"""

import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from paper9_exact_gis_baseline_benchmark import STATES as STATE_LIST, auc, read_csv
from paper9_exploration_bias_control import GRID, fit_pu_local
from paper9_geographic_transfer_benchmark import (
    CRITICAL_GROUPS,
    MRDS_ZIP,
    STATES,
    choose_coord_fields,
    group_for,
    is_gold,
    parse_float,
    state_for,
)

PROJECT = Path(__file__).resolve().parents[1]
# the imported module carries a stale absolute path; derive it locally instead
MRDS_ZIP = PROJECT / "data" / "raw" / "mrds_flat_csv.zip"
OUT_JSON = PROJECT / "results" / "paper9_survey_effort_discriminator.json"
OUT_CSV = PROJECT / "results" / "paper9_survey_effort_discriminator.csv"
RADII = [5, 10, 25, 50, 100]
SEEDS = [818, 202, 4711]


def load_split_points():
    """Split non-gold MRDS records into critical and non-critical sets."""
    with zipfile.ZipFile(MRDS_ZIP) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt", ".tsv"))]
        sizes = {i.filename: i.file_size for i in zf.infolist()}
        member = sorted(members, key=lambda n: sizes.get(n, 0), reverse=True)[0]
        sample = zf.open(member).read(8192).decode("utf-8", errors="replace")
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        reader = csv.DictReader(
            (l.decode("utf-8", errors="replace") for l in zf.open(member)), delimiter=delim)
        lat_f, lon_f = choose_coord_fields(reader.fieldnames or [])
        critical, noncritical = [], []
        n_gold = 0
        for row in reader:
            lat, lon = parse_float(row.get(lat_f)), parse_float(row.get(lon_f))
            if lat is None or lon is None or state_for(lat, lon) is None:
                continue
            text = " ".join(str(v) for v in row.values() if v is not None)
            if is_gold(text):
                n_gold += 1
                continue
            (critical if group_for(text) else noncritical).append((lat, lon))
    return critical, noncritical, n_gold


def nearest_and_counts(rows, points, radii, chunk=2500):
    """Nearest distance (km) and counts within each radius, for every grid cell."""
    glat = np.array([float(r["latitude"]) for r in rows])
    glon = np.array([float(r["longitude"]) for r in rows])
    if not points:
        return np.full(len(rows), 9999.0), {r: np.zeros(len(rows)) for r in radii}
    plat = np.radians(np.array([p[0] for p in points]))
    plon = np.radians(np.array([p[1] for p in points]))
    rlat, rlon = np.radians(glat), np.radians(glon)
    nearest = np.full(len(rows), 9999.0)
    counts = {r: np.zeros(len(rows)) for r in radii}
    for s in range(0, len(plat), chunk):
        pa, po = plat[s:s + chunk], plon[s:s + chunk]
        dlat = rlat[:, None] - pa[None, :]
        dlon = rlon[:, None] - po[None, :]
        h = (np.sin(dlat / 2) ** 2
             + np.cos(rlat)[:, None] * np.cos(pa)[None, :] * np.sin(dlon / 2) ** 2)
        d = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        nearest = np.minimum(nearest, d.min(axis=1))
        for r in radii:
            counts[r] += (d <= r).sum(axis=1)
    return nearest, counts


def kernel_block(dist):
    n = len(dist)
    b = [np.exp(-dist / r).reshape(n, 1) for r in RADII]
    b.append((1.0 / (1.0 + dist)).reshape(n, 1))
    return b


def standardize(blocks):
    x = np.hstack(blocks)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def evaluate(rows, x, labels, tag, results, per):
    for state in STATE_LIST:
        idx = [i for i, r in enumerate(rows) if r["state"] == state]
        y = [labels[i] for i in idx]
        aucs = []
        for seed in SEEDS:
            sc = fit_pu_local(rows, x, [s for s in STATE_LIST if s != state], seed=seed)
            aucs.append(auc(y, sc[idx]))
        per.setdefault(tag, {})[state] = float(np.mean(aucs))
        results.append({"feature_set": tag, "test_state": state,
                        "mean_auc": round(float(np.mean(aucs)), 4),
                        "sd_auc": round(float(np.std(aucs, ddof=1)), 4)})


def main():
    rows = read_csv(GRID)
    labels = [int(r["known_gold_positive"]) for r in rows]

    critical, noncritical, n_gold = load_split_points()
    print("non-gold records in the four states: critical %d, non-critical %d "
          "(gold records excluded: %d)" % (len(critical), len(noncritical), n_gold))

    d_crit, c_crit = nearest_and_counts(rows, critical, RADII)
    d_non, c_non = nearest_and_counts(rows, noncritical, RADII)

    results, per = [], {}
    evaluate(rows, standardize(kernel_block(d_crit)), labels,
             "A_critical_nearest", results, per)
    evaluate(rows, standardize(kernel_block(d_non)), labels,
             "B_noncritical_nearest", results, per)
    evaluate(rows, standardize([np.log1p(c_non[r]).reshape(len(rows), 1) for r in RADII]),
             labels, "C_noncritical_density", results, per)
    evaluate(rows, standardize(kernel_block(d_crit) + kernel_block(d_non)
                               + [np.log1p(c_non[r]).reshape(len(rows), 1) for r in RADII]),
             labels, "D_critical_plus_effort", results, per)

    for tag in ["A_critical_nearest", "B_noncritical_nearest",
                "C_noncritical_density", "D_critical_plus_effort"]:
        m = np.mean([per[tag][s] for s in STATE_LIST])
        print("%-24s mean AUC=%.4f  " % (tag, m)
              + "  ".join("%s %.3f" % (s[:2], per[tag][s]) for s in STATE_LIST))

    a = float(np.mean([per["A_critical_nearest"][s] for s in STATE_LIST]))
    b = float(np.mean([per["B_noncritical_nearest"][s] for s in STATE_LIST]))
    c = float(np.mean([per["C_noncritical_density"][s] for s in STATE_LIST]))
    d = float(np.mean([per["D_critical_plus_effort"][s] for s in STATE_LIST]))

    summary = {
        "counts": {"critical_records": len(critical),
                   "noncritical_records": len(noncritical),
                   "gold_records_excluded": n_gold},
        "seeds": SEEDS,
        "mean_auc": {"A_critical_nearest": round(a, 4),
                     "B_noncritical_nearest": round(b, 4),
                     "C_noncritical_density": round(c, 4),
                     "D_critical_plus_effort": round(d, 4)},
        "critical_advantage_over_noncritical": round(a - b, 4),
        "interpretation": (
            "If A is close to B, geologically irrelevant records predict gold about "
            "as well as critical-mineral records, and the signal should be described "
            "as survey effort rather than mineral-system context. A clear margin for "
            "A supports the mineral-system reading."),
        "per_state": per,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    print("\ncritical advantage over geologically irrelevant records: %+.4f" % (a - b))
    print(OUT_JSON)


if __name__ == "__main__":
    main()
