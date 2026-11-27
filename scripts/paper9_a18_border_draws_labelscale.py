"""A18: border row, draw count and label scale. Pre-spec: results/paper9_a18_PRESPEC.md. Run: python paper9_a18_border_draws_labelscale.py [bc|states|static]"""
import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
import paper9_boundaries as BND  # noqa: E402
import paper9_a14_mask_scaling_joint as a14  # noqa: E402
from paper9_a4a8_enrichment_blocks import block_ids, resamples, CRIT_COL  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import GRID_CSV, RESULTS, LOSO_SEEDS, STATES, STATE_BOX, BC_SEED_OFFSETS  # noqa: E402
from paper9_exact_gis_baseline_benchmark import predict  # noqa: E402
from paper9_exploration_bias_control import kernels, scalars  # noqa: E402
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile  # noqa: E402

PART = sys.argv[1] if len(sys.argv) > 1 else "static"
OUT = RESULTS / f"paper9_a18_{PART}_results.json"
NBIG = 2000
T0 = time.time()


def log(*a):
    print(*a, f"[{time.time() - T0:.0f}s]", flush=True)


def q(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def draw_summary(d):
    d = np.asarray(d, float)
    ends = [float(np.quantile(d[i:i + 300], 0.025)) for i in range(0, len(d) - 299, 300)]
    return {"draws": int(len(d)), "ci": q(d), "ci_first300": q(d[:300]), "share_below_zero": float((d < 0).mean()), "mean": float(d.mean()),
            "lower_end_sd_across_300_sets": float(np.std(ends)) if len(ends) > 1 else None}


def bc_setup():
    west_gold, west_context = b.read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west = make_grid("Western_US_MRDS", b.WEST, west_gold, west_context)
    bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west])
    bl = np.array([[r["latitude"], r["longitude"]] for r in bc])
    yw = np.array([int(r["known_gold_positive"]) for r in west])
    yb = np.array([int(r["known_gold_positive"]) for r in bc])
    wd0 = {g: np.array([r[f"distance_to_{g}_km"] for r in west]) for g in b.BC_GROUPS}
    bd0 = {g: np.array([r[f"distance_to_{g}_km"] for r in bc]) for g in b.BC_GROUPS}
    return wl, bl, yw, yb, b.bc_raw(wd0), b.bc_raw(bd0), bd0


def part_bc():
    wl, bl, yw, yb, rw, rb, bd0 = bc_setup()
    trn = np.where(BND.us_land(wl[:, 0], wl[:, 1]))[0]
    off = BND.bc_province(bl[:, 0], bl[:, 1])
    hand = a14.inside(bl[:, 0], bl[:, 1], a14.BC_POLY)
    row60 = np.isclose(bl[:, 0], 60.0)
    masks = {"official": off, "official_no60": off & ~row60, "intersection": off & hand, "union": off | hand}
    basef = -bd0["all_nongold"]
    mu, sd = rw[trn].mean(0), rw[trn].std(0)
    sd[sd == 0] = 1.0
    ms = [m for o in BC_SEED_OFFSETS for m in b.fit_models_bc((rw - mu) / sd, yw, trn, o)]
    full = np.mean([m.predict_proba((rb - mu) / sd)[:, 1] for m in ms], axis=0)
    out = {"row60_cells_in_official": int((off & row60).sum()), "row60_positives_in_official": int(yb[off & row60].sum()), "masks": {}}
    te = {k: np.where(v)[0] for k, v in masks.items()}
    for k in masks:
        s = a14.summary(yb[te[k]], full[te[k]], basef[te[k]], bl[te[k], 0], bl[te[k], 1], 85000)
        out["masks"][k] = {x: s[x] for x in ("n", "pos", "auc_model", "auc_baseline", "diff", "diff_ci_test")}
    tid = block_ids(wl[trn, 0], wl[trn, 1], 100.0)
    tu = np.unique(tid)
    tmem = {u: trn[tid == u] for u in tu}
    emem = {}
    for k in masks:
        eid = block_ids(bl[te[k], 0], bl[te[k], 1], 100.0)
        eu, einv = np.unique(eid, return_inverse=True)
        emem[k] = [te[k][einv == j] for j in range(len(eu))]
    rng = np.random.default_rng(86000)
    rngs = {"official": rng, "official_no60": np.random.default_rng(86001), "intersection": np.random.default_rng(86002), "union": np.random.default_rng(86003)}
    d = {k: [] for k in masks}
    for it in range(NBIG):
        tr = np.concatenate([tmem[u] for u in rng.choice(tu, len(tu), replace=True)])
        if yw[tr].sum() < 5 or yw[tr].sum() == len(tr):
            continue
        m_, s_ = rw[tr].mean(0), rw[tr].std(0)
        s_[s_ == 0] = 1.0
        mm = b.fit_models_bc((rw - m_) / s_, yw, tr, BC_SEED_OFFSETS[0])
        sc = np.mean([m.predict_proba((rb - m_) / s_)[:, 1] for m in mm], axis=0)
        for k in masks:
            g = emem[k]
            idx = np.concatenate([g[i] for i in rngs[k].integers(0, len(g), len(g))])
            yy = yb[idx]
            if 0 < yy.sum() < len(yy):
                d[k].append(b.fast_auc(yy, sc[idx]) - b.fast_auc(yy, basef[idx]))
        if (it + 1) % 100 == 0:
            for k in masks:
                out["masks"][k]["joint"] = draw_summary(d[k])
            OUT.write_text(json.dumps(out, indent=1))
            log("bc draws", it + 1, {k: [round(t, 4) for t in q(d[k])] for k in masks})
    for k in masks:
        out["masks"][k]["joint"] = draw_summary(d[k])
    OUT.write_text(json.dumps(out, indent=1))
    log("BC DONE", json.dumps({k: (round(v["diff"], 4), [round(t, 4) for t in v["joint"]["ci"]], [round(t, 4) for t in v["joint"]["ci_first300"]],
                                   round(v["joint"]["share_below_zero"], 3)) for k, v in out["masks"].items()}))


def state_setup():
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
    raw = {"G": np.hstack(kernels(rows, gd)[0] + scalars(rows, gs)[0]),
           "M2": np.hstack(kernels(rows, [c for c in hdr if c.startswith("distance_to_nongold_")])[0])}
    dcrit = np.array([float(r[CRIT_COL]) for r in rows])
    dgold = np.array([float(r["distance_to_nearest_gold_km"]) for r in rows])
    return y, st, lat, lon, ok, raw, dcrit, dgold


PAIRS = [("G", "B1"), ("M2", "B1"), ("G", "M2")]


def part_states():
    y5, st, lat, lon, ok, RAW, dcrit, dgold = state_setup()
    base = -dcrit
    out = {"label_5km_reproduced": bool(((dgold <= 5).astype(int) == y5).all())}
    log("label guard", out["label_5km_reproduced"])

    def fit(name, yy, tr, te, seeds):
        raw = RAW[name]
        mu, sd = raw[tr].mean(0), raw[tr].std(0)
        sd[sd == 0] = 1.0
        x = (raw - mu) / sd
        ms = [m for s in seeds for m in b.fit_models_loso(x, yy, tr, s)]
        return np.mean([predict(w, x[te]) for w in ms], axis=0)

    for ri, radius in enumerate((5.0, 7.5, 10.0, 15.0)):
        yy = y5 if radius == 5.0 else (dgold <= radius).astype(int)
        nj = NBIG if radius == 5.0 else 300
        out[str(radius)] = {}
        for si, state in enumerate(STATES):
            tr = np.where(np.isin(st, [s for s in STATES if s != state]) & ok)[0]
            te = np.where((st == state) & ok)[0]
            yt = yy[te]
            sc = {n: fit(n, yy, tr, te, LOSO_SEEDS) for n in RAW}
            sc["B1"] = base[te]
            rec = {"n": int(len(te)), "pos": int(yt.sum()), "train_n": int(len(tr)), "train_pos": int(yy[tr].sum()),
                   "auc": {k: b.fast_auc(yt, v) for k, v in sc.items()}}
            rs, _ = resamples(block_ids(lat[te], lon[te], 100.0), 90000 + si + 10 * ri)
            dt = {p: [] for p in PAIRS}
            for idx in rs:
                yb = yt[idx]
                if 0 < yb.sum() < len(yb):
                    a = {k: b.fast_auc(yb, v[idx]) for k, v in sc.items()}
                    for p in PAIRS:
                        dt[p].append(a[p[0]] - a[p[1]])
            rng = np.random.default_rng(91000 + si + 10 * ri)
            tid = block_ids(lat[tr], lon[tr], 100.0)
            tu = np.unique(tid)
            tm = {u: tr[tid == u] for u in tu}
            eid = block_ids(lat[te], lon[te], 100.0)
            eu, einv = np.unique(eid, return_inverse=True)
            em = [np.where(einv == k)[0] for k in range(len(eu))]
            dj = {p: [] for p in PAIRS}
            for k in range(nj):
                trb = np.concatenate([tm[u] for u in rng.choice(tu, len(tu), replace=True)])
                s2 = {n: fit(n, yy, trb, te, [818]) for n in RAW}
                s2["B1"] = base[te]
                idx = np.concatenate([em[i] for i in rng.integers(0, len(eu), len(eu))])
                yb = yt[idx]
                if 0 < yb.sum() < len(yb):
                    a = {n: b.fast_auc(yb, v[idx]) for n, v in s2.items()}
                    for p in PAIRS:
                        dj[p].append(a[p[0]] - a[p[1]])
            rec["diff"] = {f"{p[0]}-{p[1]}": {"point": rec["auc"][p[0]] - rec["auc"][p[1]], "ci_test": q(dt[p]), "joint": draw_summary(dj[p])} for p in PAIRS}
            out[str(radius)][state] = rec
            OUT.write_text(json.dumps(out, indent=1))
            log(radius, state, json.dumps({"pos": rec["pos"], "n": rec["n"], "auc": {k: round(v, 3) for k, v in rec["auc"].items()},
                                           "joint": {k: [round(v["point"], 3)] + [round(t, 3) for t in v["joint"]["ci"]] + [round(v["joint"]["share_below_zero"], 3)]
                                                     for k, v in rec["diff"].items()},
                                           "first300": {k: [round(t, 4) for t in v["joint"]["ci_first300"]] for k, v in rec["diff"].items()}}))
    log("STATES DONE")


def part_static():
    out = {}
    y5, st, lat, lon, ok, _, dcrit, dgold = state_setup()
    out["states"] = {}
    for radius in (5.0, 7.5, 10.0, 15.0):
        yy = (dgold <= radius).astype(int)
        out["states"][str(radius)] = {}
        for state in STATES:
            te = np.where((st == state) & ok)[0]
            ind = (dcrit[te] <= radius).astype(float)
            yt = yy[te]
            out["states"][str(radius)][state] = {"n": int(len(te)), "pos": int(yt.sum()), "share_pos_with_context": float(ind[yt == 1].mean()),
                                                 "share_other_with_context": float(ind[yt == 0].mean()), "auc_indicator": b.fast_auc(yt, ind),
                                                 "auc_distance": b.fast_auc(yt, -dcrit[te])}
    wl, bl, yw, yb, rw, rb, bd0 = bc_setup()
    off = BND.bc_province(bl[:, 0], bl[:, 1])
    te = np.where(off)[0]
    ind = (bd0["all_nongold"][te] <= 20).astype(float)
    out["bc_20km"] = {"n": int(len(te)), "pos": int(yb[te].sum()), "share_pos_with_context": float(ind[yb[te] == 1].mean()),
                      "share_other_with_context": float(ind[yb[te] == 0].mean()), "auc_indicator": b.fast_auc(yb[te], ind),
                      "auc_distance": b.fast_auc(yb[te], -bd0["all_nongold"][te])}
    # positive British Columbia cells outside the official mask, classed from every Natural Earth admin-1 polygon
    with zipfile.ZipFile(BND.ZIP) as z:
        stem = [n for n in z.namelist() if n.endswith(".shp")][0][:-4]
        recs = BND.read_dbf(z.read(stem + ".dbf"))
        shapes = BND.read_shp(z.read(stem + ".shp"))
    drop = np.where((yb == 1) & ~off)[0]
    la, lo = bl[drop, 0], bl[drop, 1]
    where = ["none (water)"] * len(drop)
    for rec, rings in zip(recs, shapes):
        if rec.get("adm0_a3") not in ("CAN", "USA") or not rings:
            continue
        hit = BND._inside(la, lo, [np.asarray(r) for r in rings])
        for i in np.where(hit)[0]:
            where[i] = rec.get("name", "?")
    out["bc_dropped_positive_cells"] = [{"lat": float(a), "lon": float(o), "inside": w, "on_lat60": bool(np.isclose(a, 60.0)),
                                         "km_to_nearest_nongold": float(bd0["all_nongold"][i])} for a, o, w, i in zip(la, lo, where, drop)]
    out["bc_dropped_summary"] = {w: where.count(w) for w in sorted(set(where))}
    out["bc_grid_cells"] = int(len(bl))
    out["bc_positive_total"] = int(yb.sum())
    OUT.write_text(json.dumps(out, indent=1))
    log(json.dumps(out["states"]["5.0"]), json.dumps(out["bc_20km"]))
    log("dropped", json.dumps(out["bc_dropped_summary"]), json.dumps(out["bc_dropped_positive_cells"]))


if __name__ == "__main__":
    {"bc": part_bc, "states": part_states, "static": part_static}[PART]()
