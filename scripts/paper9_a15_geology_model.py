"""A15: geology and geophysics model through the baseline comparison. Pre-spec: results/paper9_a15_PRESPEC.md."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
import paper9_boundaries as BND  # noqa: E402
from paper9_a4a8_enrichment_blocks import block_ids, resamples, enr_ties, CRIT_COL  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import GRID_CSV, RESULTS, LOSO_SEEDS, STATES, STATE_BOX, nearest_many  # noqa: E402
from paper9_exact_gis_baseline_benchmark import predict  # noqa: E402
from paper9_exploration_bias_control import kernels, scalars  # noqa: E402

NJ = 300
rows = list(csv.DictReader(open(GRID_CSV, encoding="utf-8")))
hdr = list(rows[0])
y = np.array([int(r["known_gold_positive"]) for r in rows])
st = np.array([r["state"] for r in rows])
lat = np.array([float(r["latitude"]) for r in rows])
lon = np.array([float(r["longitude"]) for r in rows])
nb = STATE_BOX["Nevada"]
inbox = (st == "California") & (lat >= nb["lat"][0]) & (lat <= nb["lat"][1]) & (lon >= nb["lon"][0]) & (lon <= nb["lon"][1])
ok = BND.us_land(lat, lon) & ~inbox
gd = [c for c in hdr if c.startswith("distance_to_sgmc_")]
gs = [c for c in hdr if c.startswith("sgmc_contains_") or c.startswith("sgmc_fault")]
gs += [c for c in hdr if (c.startswith("usgs_magnetic_") or c.startswith("usgs_gravity")) and "nearest_distance" not in c]
kb, _ = kernels(rows, gd)
sb, _ = scalars(rows, gs)
RAW = {"G": np.hstack(kb + sb)}
ob, _ = kernels(rows, [c for c in hdr if c.startswith("distance_to_nongold_")])
RAW["M2"] = np.hstack(ob)
RAW["MG"] = np.hstack([RAW["M2"], RAW["G"]])
print("G features", RAW["G"].shape[1], "distance cols", gd, "scalar cols", gs, flush=True)
base = -np.array([float(r[CRIT_COL]) for r in rows])
PAIRS = [("G", "B1"), ("MG", "M2"), ("MG", "B1"), ("G", "M2"), ("M2", "B1")]


def fit(name, tr, te, seeds):
    raw = RAW[name]
    mu, sd = raw[tr].mean(0), raw[tr].std(0)
    sd[sd == 0] = 1.0
    x = (raw - mu) / sd
    ms = [m for s in seeds for m in b.fit_models_loso(x, y, tr, s)]
    return np.mean([predict(w, x[te]) for w in ms], axis=0)


def q(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


out = {}
t0 = time.time()
for si, state in enumerate(STATES):
    tr = np.where(np.isin(st, [s for s in STATES if s != state]) & ok)[0]
    te = np.where((st == state) & ok)[0]
    yt = y[te]
    sc = {n: fit(n, tr, te, LOSO_SEEDS) for n in RAW}
    sc["B1"] = base[te]
    rec = {"n": int(len(te)), "pos": int(yt.sum()), "auc": {k: b.fast_auc(yt, v) for k, v in sc.items()},
           "enr10": {k: enr_ties(yt, v, 0.10) for k, v in sc.items()}}
    rs, _ = resamples(block_ids(lat[te], lon[te], 100.0), 90000 + si)
    dt = {p: [] for p in PAIRS}
    for idx in rs:
        yy = yt[idx]
        if 0 < yy.sum() < len(yy):
            a = {k: b.fast_auc(yy, v[idx]) for k, v in sc.items()}
            for p in PAIRS:
                dt[p].append(a[p[0]] - a[p[1]])
    rng = np.random.default_rng(91000 + si)
    tid = block_ids(lat[tr], lon[tr], 100.0)
    tu = np.unique(tid)
    tm = {u: tr[tid == u] for u in tu}
    eid = block_ids(lat[te], lon[te], 100.0)
    eu, einv = np.unique(eid, return_inverse=True)
    em = [np.where(einv == k)[0] for k in range(len(eu))]
    dj = {p: [] for p in PAIRS}
    for k in range(NJ):
        trb = np.concatenate([tm[u] for u in rng.choice(tu, len(tu), replace=True)])
        s2 = {n: fit(n, trb, te, [818]) for n in RAW}
        s2["B1"] = base[te]
        idx = np.concatenate([em[i] for i in rng.integers(0, len(eu), len(eu))])
        yy = yt[idx]
        if 0 < yy.sum() < len(yy):
            a = {n: b.fast_auc(yy, v[idx]) for n, v in s2.items()}
            for p in PAIRS:
                dj[p].append(a[p[0]] - a[p[1]])
    rec["diff"] = {f"{p[0]}-{p[1]}": {"point": rec["auc"][p[0]] - rec["auc"][p[1]], "ci_test": q(dt[p]), "ci_joint": q(dj[p])} for p in PAIRS}
    d = np.full(len(rows), np.inf)
    d[tr] = nearest_many(lat[tr], lon[tr], [(lat[i], lon[i]) for i in te])
    rec["deadzone"] = {str(r): {n: b.fast_auc(yt, fit(n, tr[d[tr] > r], te, LOSO_SEEDS)) for n in ("G", "M2", "MG")} for r in (25, 50)}
    out[state] = rec
    print(state, json.dumps({"n": rec["n"], "pos": rec["pos"], "auc": {k: round(v, 3) for k, v in rec["auc"].items()},
                             "enr": {k: round(v, 2) for k, v in rec["enr10"].items()},
                             "diff_joint": {k: [round(v["point"], 3)] + [round(t, 3) for t in v["ci_joint"]] for k, v in rec["diff"].items()},
                             "deadzone": {r: {n: round(a, 3) for n, a in v.items()} for r, v in rec["deadzone"].items()}}),
          f"{time.time() - t0:.0f}s", flush=True)
    (RESULTS / "paper9_a15_results.json").write_text(json.dumps(out, default=float))
rule = {}
for s, o in out.items():
    ci = o["diff"]["G-B1"]["ci_joint"]
    rule[s] = {"G_vs_B1": "geology beats baseline" if ci[0] > 0 else ("baseline beats geology" if ci[1] < 0 else "undecided"),
               "geology_adds_to_M2": bool(o["diff"]["MG-M2"]["ci_joint"][0] > 0)}
out["decision"] = rule
(RESULTS / "paper9_a15_results.json").write_text(json.dumps(out, default=float))
print("DECISION", json.dumps(rule), flush=True)
