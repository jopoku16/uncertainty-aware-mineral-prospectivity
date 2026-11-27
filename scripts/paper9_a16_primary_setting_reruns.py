"""A16: supporting analyses rerun in the primary setting. Pre-spec: results/paper9_a16_PRESPEC.md."""
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
import paper9_boundaries as BND  # noqa: E402
from paper9_a4a8_enrichment_blocks import block_ids, resamples, CRIT_COL  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import (RESULTS, LOSO_SEEDS, STATES, BC_SEED_OFFSETS, STATE_BOX, nearest_many,  # noqa: E402
                                                    read_mrds_by_state, state_for)
from paper9_exact_gis_baseline_benchmark import predict  # noqa: E402
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile  # noqa: E402
from paper9_survey_effort_discriminator import load_split_points, nearest_and_counts  # noqa: E402

OUT = RESULTS / "paper9_a16_results.json"
out = {}
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def save():
    OUT.write_text(json.dumps(out, default=float))


def q(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def scaled(raw, tr):
    mu, sd = raw[tr].mean(0), raw[tr].std(0)
    sd[sd == 0] = 1.0
    return (raw - mu) / sd


def pts_dist(la, lo, pts, chunk=300):
    res, cnt = np.full(len(la), 9999.0), np.zeros(len(la))
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return res, cnt
    for s in range(0, len(la), chunk):
        D = b.dist_matrix(la[s:s + chunk], lo[s:s + chunk], pts)
        res[s:s + chunk] = D.min(axis=1)
        cnt[s:s + chunk] = (D <= 25).sum(axis=1)
    return res, cnt


def paired(yv, a, c, la, lo, seed):
    rs, _ = resamples(block_ids(la, lo, 100.0), seed)
    d = []
    for idx in rs:
        yy = yv[idx]
        if 0 < yy.sum() < len(yy):
            d.append(b.fast_auc(yy, a[idx]) - b.fast_auc(yy, c[idx]))
    return [b.fast_auc(yv, a) - b.fast_auc(yv, c)] + q(d)


def auc_ci(yv, a, la, lo, seed):
    rs, _ = resamples(block_ids(la, lo, 100.0), seed)
    d = [b.fast_auc(yv[i], a[i]) for i in rs if 0 < yv[i].sum() < len(i)]
    return [b.fast_auc(yv, a)] + q(d)


def topset(s):
    k = max(1, round(len(s) * 0.10))
    return set(np.argsort(-s, kind="mergesort")[:k].tolist())


def jaccard(scores):
    sets = [topset(s) for s in scores]
    return float(np.mean([len(a & c) / len(a | c) for a, c in itertools.combinations(sets, 2)]))


def strat_auc(yv, s, strata):
    num = den = 0.0
    for k in np.unique(strata):
        m = strata == k
        p, n = s[m][yv[m] == 1], s[m][yv[m] == 0]
        if len(p) and len(n):
            num += (p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()
            den += len(p) * len(n)
    return num / den if den else float("nan")


S = b.loso_setup("Nevada")
rows, cols, st, y, lat, lon, gmap = S["rows"], S["cols"], S["states_arr"], S["y_all"], S["lat"], S["lon"], S["group_of_col"]
n = len(rows)
nb = STATE_BOX["Nevada"]
inbox = (st == "California") & (lat >= nb["lat"][0]) & (lat <= nb["lat"][1]) & (lon >= nb["lon"][0]) & (lon <= nb["lon"][1])
ok = BND.us_land(lat, lon) & ~inbox
stored = {c: np.array([float(r[c]) for r in rows]) for c in cols}
RAW0 = b.loso_raw(stored, cols)
dg = np.array([float(r["distance_to_nearest_gold_km"]) for r in rows])
gold, context, context_all = read_mrds_by_state()
all_gold = [p for s in STATES for p in gold[s]]
crit, noncrit, _ = load_split_points()
by_state = {s: [] for s in STATES}
for p in list(crit) + list(noncrit):
    s_ = state_for(p[0], p[1])
    if s_:
        by_state[s_].append((p[0], p[1]))
_, cnt = nearest_and_counts(rows, noncrit, [10, 25, 50])


def fit_state(raw, labels, tr, te, seeds=LOSO_SEEDS):
    x = scaled(raw, tr)
    ms = [m for s in seeds for m in b.fit_models_loso(x, labels, tr, s)]
    return np.mean([predict(w, x[te]) for w in ms], axis=0)


# co-located removal features (states)
RAW_F1 = {}
SHARE = {}
for d_km in (0.1, 1.0):
    dist = {c: stored[c].copy() for c in cols}
    for s in STATES:
        idx = np.where(st == s)[0]
        for c in cols:
            g = gmap[c]
            pts = np.asarray(context_all[s] if g == "all" else context[s][g], float).reshape(-1, 2)
            if len(pts):
                near, _ = pts_dist(pts[:, 0], pts[:, 1], all_gold)
                if g == "all":
                    SHARE[(s, d_km)] = float((near <= d_km).mean())
                pts = pts[near > d_km]
            dist[c][idx], _ = pts_dist(lat[idx], lon[idx], pts)
    RAW_F1[d_km] = (b.loso_raw(dist, cols), -dist[CRIT_COL])
    log("co-located features", d_km)

base0 = -stored[CRIT_COL]
for si, state in enumerate(STATES):
    tr = np.where(np.isin(st, [s for s in STATES if s != state]) & ok)[0]
    te = np.where((st == state) & ok)[0]
    yt, la, lo = y[te], lat[te], lon[te]
    rec = {"n": int(len(te)), "pos": int(yt.sum())}
    m2 = fit_state(RAW0, y, tr, te)
    b1 = base0[te]
    rec["auc_model"], rec["auc_baseline"] = b.fast_auc(yt, m2), b.fast_auc(yt, b1)
    # 1 dead zones
    d = np.full(n, np.inf)
    d[tr] = nearest_many(lat[tr], lon[tr], [(lat[i], lon[i]) for i in te])
    rec["deadzone"] = {str(r): b.fast_auc(yt, fit_state(RAW0, y, tr[d[tr] > r], te)) for r in (10, 25, 50, 75, 100)}
    # 2 distance to training positives, 3 null
    trp = tr[y[tr] == 1]
    dpos = b.dist_matrix(la[yt == 1], lo[yt == 1], np.column_stack([lat[trp], lon[trp]])).min(axis=1)
    rec["pos_distance"] = {"min": float(dpos.min()), "q25": float(np.quantile(dpos, .25)), "median": float(np.median(dpos)),
                           "q75": float(np.quantile(dpos, .75)), "below_50": int((dpos < 50).sum())}
    null = -b.dist_matrix(la, lo, np.column_stack([lat[trp], lon[trp]])).min(axis=1).astype(float)
    rec["null"] = {"auc": auc_ci(yt, null, la, lo, 93000 + si), "baseline_minus_null": paired(yt, b1, null, la, lo, 93100 + si),
                   "model_minus_null": paired(yt, m2, null, la, lo, 93200 + si)}
    # 4 effort thirds on covered cells
    ei = np.column_stack([np.log1p(cnt[r][te]) for r in (10, 25, 50)])
    ei = ((ei - ei.mean(0)) / (ei.std(0) + 1e-9)).mean(1)
    strata = np.empty(len(te), int)
    for k, ch in enumerate(np.array_split(np.argsort(ei, kind="stable"), 3)):
        strata[ch] = k
    rec["effort"] = {"positives_by_third": [int(yt[strata == k].sum()) for k in range(3)], "cells_by_third": [int((strata == k).sum()) for k in range(3)],
                     "within_third_auc_model": strat_auc(yt, m2, strata), "within_third_auc_baseline": strat_auc(yt, b1, strata),
                     "auc_by_third_model": [b.fast_auc(yt[strata == k], m2[strata == k]) if 10 <= yt[strata == k].sum() else None for k in range(3)],
                     "auc_by_third_baseline": [b.fast_auc(yt[strata == k], b1[strata == k]) if 10 <= yt[strata == k].sum() else None for k in range(3)]}
    # 5 stability
    seeds = [fit_state(RAW0, y, tr, te, [818 + k]) for k in range(20)]
    rng = np.random.default_rng(94000 + si)
    tid = block_ids(lat[tr], lon[tr], 100.0)
    tu = np.unique(tid)
    blocks = []
    for _ in range(20):
        trb = np.concatenate([tr[tid == u] for u in rng.choice(tu, len(tu), replace=True)])
        blocks.append(fit_state(RAW0, y, trb, te, [818]))
    rec["stability"] = {"jaccard_seeds": jaccard(seeds), "jaccard_train_blocks": jaccard(blocks),
                        "auc_range_train_blocks": [float(min(b.fast_auc(yt, s_) for s_ in blocks)), float(max(b.fast_auc(yt, s_) for s_ in blocks))]}
    # 6 label radius
    rec["label_radius"] = {}
    for radius in (2.5, 7.5, 10.0):
        lab = (dg <= radius).astype(int)
        sc = fit_state(RAW0, lab, tr, te)
        rec["label_radius"][str(radius)] = {"pos": int(lab[te].sum()), "diff": paired(lab[te], sc, b1, la, lo, 95000 + si)}
    # 7 co-located
    rec["colocated"] = {}
    for d_km, (raw, bs) in RAW_F1.items():
        sc = fit_state(raw, y, tr, te)
        rec["colocated"][str(d_km)] = {"share_removed": SHARE[(state, d_km)], "auc_model": b.fast_auc(yt, sc), "auc_baseline": b.fast_auc(yt, bs[te]),
                                       "diff": paired(yt, sc, bs[te], la, lo, 96000 + si)}
    # 8 other baselines
    d_any, c_any = pts_dist(la, lo, by_state[state])
    _, c_crit = pts_dist(la, lo, context_all[state])
    rec["other_baselines"] = {k: {"auc": b.fast_auc(yt, v), "model_minus": paired(yt, m2, v, la, lo, 97000 + si)}
                              for k, v in {"any_record_distance": -d_any, "critical_count_25km": c_crit, "any_count_25km": c_any}.items()}
    out[state] = rec
    save()
    log(state, json.dumps({k: rec[k] for k in ("n", "pos", "deadzone", "pos_distance", "effort", "stability")}, default=lambda v: round(float(v), 3)))
    log(state, "null", rec["null"], "radius", rec["label_radius"], "coloc", rec["colocated"], "other", rec["other_baselines"])

# British Columbia
west_gold, west_context = b.read_western_mrds()
bc_gold, bc_context, _ = read_bc_minfile()


def bc_grids(wctx, bctx):
    west = make_grid("Western_US_MRDS", b.WEST, west_gold, wctx)
    bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bctx)
    wd = {g: np.array([r[f"distance_to_{g}_km"] for r in west]) for g in b.BC_GROUPS}
    bd = {g: np.array([r[f"distance_to_{g}_km"] for r in bc]) for g in b.BC_GROUPS}
    return west, bc, wd, bd


west, bc, wd0, bd0 = bc_grids(west_context, bc_context)
wl = np.array([[r["latitude"], r["longitude"]] for r in west])
bl = np.array([[r["latitude"], r["longitude"]] for r in bc])
yw = np.array([int(r["known_gold_positive"]) for r in west])
yb_all = np.array([int(r["known_gold_positive"]) for r in bc])
trw = np.where(BND.us_land(wl[:, 0], wl[:, 1]))[0]
teb = np.where(BND.bc_province(bl[:, 0], bl[:, 1]))[0]
yb, la, lo = yb_all[teb], bl[teb, 0], bl[teb, 1]


def bc_fit(wd, bd, tr, offs=BC_SEED_OFFSETS):
    rw, rb = b.bc_raw(wd), b.bc_raw(bd)
    mu, sd = rw[tr].mean(0), rw[tr].std(0)
    sd[sd == 0] = 1.0
    ms = [m for off in offs for m in b.fit_models_bc((rw - mu) / sd, yw, tr, off)]
    return np.mean([m.predict_proba(((rb - mu) / sd)[teb])[:, 1] for m in ms], axis=0)


rec = {"n": int(len(teb)), "pos": int(yb.sum())}
m2 = bc_fit(wd0, bd0, trw)
b1 = -bd0["all_nongold"][teb]
rec["auc_model"], rec["auc_baseline"] = b.fast_auc(yb, m2), b.fast_auc(yb, b1)
trp = trw[yw[trw] == 1]
Dp = b.dist_matrix(la, lo, wl[trp])
dpos = Dp[yb == 1].min(axis=1)
rec["pos_distance"] = {"min": float(dpos.min()), "median": float(np.median(dpos))}
null = -Dp.min(axis=1).astype(float)
rec["null"] = {"auc": auc_ci(yb, null, la, lo, 98000), "baseline_minus_null": paired(yb, b1, null, la, lo, 98100), "model_minus_null": paired(yb, m2, null, la, lo, 98200)}
seeds = [bc_fit(wd0, bd0, trw, [20260900 + 10000 * k]) for k in range(20)]
rng = np.random.default_rng(98300)
tid = block_ids(wl[trw, 0], wl[trw, 1], 100.0)
tu = np.unique(tid)
blocks = []
for _ in range(20):
    trb = np.concatenate([trw[tid == u] for u in rng.choice(tu, len(tu), replace=True)])
    blocks.append(bc_fit(wd0, bd0, trb, [BC_SEED_OFFSETS[0]]))
rec["stability"] = {"jaccard_seeds": jaccard(seeds), "jaccard_train_blocks": jaccard(blocks)}
_, c_any = pts_dist(la, lo, bc_context["all_nongold"])
rec["other_baselines"] = {"any_count_25km": {"auc": b.fast_auc(yb, c_any), "model_minus": paired(yb, m2, c_any, la, lo, 98400)}}
rec["colocated"] = {}
for d_km in (0.1, 1.0):
    def strip(ctx, golds):
        res, share = {}, None
        for g, pts in ctx.items():
            p = np.asarray(pts, float).reshape(-1, 2)
            if len(p) == 0:
                res[g] = pts
                continue
            near, _ = pts_dist(p[:, 0], p[:, 1], golds)
            res[g] = [pts[i] for i in np.where(near > d_km)[0]]
            if g == "all_nongold":
                share = float((near <= d_km).mean())
        return res, share
    w2, _ = strip(west_context, west_gold)
    b2, sb = strip(bc_context, bc_gold)
    _, _, wd, bd = bc_grids(w2, b2)
    sc = bc_fit(wd, bd, trw)
    bs = -bd["all_nongold"][teb]
    rec["colocated"][str(d_km)] = {"share_removed": sb, "auc_model": b.fast_auc(yb, sc), "auc_baseline": b.fast_auc(yb, bs), "diff": paired(yb, sc, bs, la, lo, 98500)}
out["British_Columbia"] = rec
save()
log("British_Columbia", json.dumps(rec, default=lambda v: round(float(v), 3)))
log("done")
