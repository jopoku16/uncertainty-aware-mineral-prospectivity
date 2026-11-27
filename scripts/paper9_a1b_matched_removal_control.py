"""A1b: matched-random removal control and cell-centred truncation for the context-removal audit.

Pre-specification: results/paper9_a1b_PRESPEC.md and paper9_a1b_PRESPEC_INTERPRETATION.md (both
written before any run).  Existing scripts and results are not modified; this file imports from them.

Usage:
  python paper9_a1b_matched_removal_control.py --domain Nevada [--draws 200]
  python paper9_a1b_matched_removal_control.py --aggregate
Each domain run writes results/paper9_a1b_part_<domain>.json; --aggregate builds the CSV, JSON,
figures and decision files.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paper9_a1_exclusion_vs_context_removal import (  # noqa: E402
    BC_SEED_OFFSETS, CRITICAL_GROUPS, GRID_CSV, LOSO_SEEDS, RESULTS, FIGURES, STATES,
    read_mrds_by_state, nearest_many,
)
from paper9_exact_gis_baseline_benchmark import (  # noqa: E402
    RADII_KM, predict, top_metrics, train_logistic,
)
from paper9_exploration_bias_control import build as build_features  # noqa: E402
from paper9_bc_minfile_external_validation import (  # noqa: E402
    BC, GROUPS as BC_GROUPS, RADII as BC_RADII, haversine, make_grid, read_bc_minfile,
    read_western_mrds, WEST,
)
from paper9_bc_minfile_buffer_audit import remove_near_gold  # noqa: E402
from paper9_bc_minfile_external_validation import feature_map as bc_feature_map, run_model as bc_run_model  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

DOMAINS = STATES + ["British_Columbia"]
RADII = [0, 5, 10, 25, 50, 75, 100]
BOOT = 1000
BLOCK_KM = 50.0
EARTH = 6371.0


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ basics ----
def fast_auc(y, s):
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def enrichment(y, s, frac=0.10):
    y = np.asarray(y)
    k = max(1, round(len(y) * frac))
    top = np.argsort(-np.asarray(s), kind="mergesort")[:k]
    return float(y[top].mean() / y.mean()) if y.mean() > 0 else float("nan")


def dist_matrix(clat, clon, pts, chunk=2500):
    """cells x records great-circle distance (km), float32."""
    if len(pts) == 0:
        return np.zeros((len(clat), 0), dtype=np.float32)
    p = np.asarray(pts, dtype=float)
    gl, go = np.radians(np.asarray(clat, dtype=float)), np.radians(np.asarray(clon, dtype=float))
    out = np.empty((len(gl), len(p)), dtype=np.float32)
    for s in range(0, len(p), chunk):
        e = min(s + chunk, len(p))
        plat, plon = np.radians(p[s:e, 0]), np.radians(p[s:e, 1])
        h = np.sin((plat[None, :] - gl[:, None]) / 2) ** 2
        h += np.cos(gl)[:, None] * np.cos(plat)[None, :] * np.sin((plon[None, :] - go[:, None]) / 2) ** 2
        out[:, s:e] = (EARTH * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))).astype(np.float32)
    return out


def min_over(D, keep=None):
    """Row-wise minimum distance over kept records; 9999 if none."""
    if D.shape[1] == 0:
        return np.full(D.shape[0], 9999.0)
    if keep is None:
        m = D.min(axis=1)
    else:
        if not keep.any():
            return np.full(D.shape[0], 9999.0)
        m = D.min(axis=1, where=keep[None, :], initial=np.inf)
    m = m.astype(float)
    m[~np.isfinite(m)] = 9999.0
    return m


def trunc_min(D, r):
    """Nearest record strictly farther than r km, per cell; 9999 if none."""
    if r <= 0:
        return min_over(D)
    if D.shape[1] == 0:
        return np.full(D.shape[0], 9999.0)
    m = D.min(axis=1, where=(D > r), initial=np.inf).astype(float)
    m[~np.isfinite(m)] = 9999.0
    return m


def blocks_for(lat, lon):
    lat0 = np.radians(np.mean(lat))
    x = np.radians(lon) * np.cos(lat0) * EARTH
    y = np.radians(lat) * EARTH
    bid = np.floor(x / BLOCK_KM).astype(int) * 100000 + np.floor(y / BLOCK_KM).astype(int)
    uniq = {}
    for i, b in enumerate(bid):
        uniq.setdefault(int(b), []).append(i)
    return [np.array(v) for v in uniq.values()]


def block_boot_auc(y, s, blocks, seed, reps=BOOT):
    rng = np.random.default_rng(seed)
    out = []
    nb = len(blocks)
    for _ in range(reps):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([blocks[i] for i in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        out.append(fast_auc(yy, s[idx]))
    q = np.quantile(out, [0.025, 0.975])
    return [float(q[0]), float(q[1])], len(blocks)


def match_Q(rng, pre, P_idx, nonP_idx, qsize, matched):
    if not matched:
        return rng.choice(nonP_idx, size=qsize, replace=False)
    used = np.zeros(len(pre), dtype=bool)
    cand = np.array(nonP_idx)
    chosen = []
    order = rng.permutation(P_idx)[:qsize]
    jitter = rng.random(len(pre)) * 1e-6
    for p in order:
        diff = np.abs(pre[cand] - pre[p]) + jitter[cand]
        diff[used[cand]] = np.inf
        j = int(np.argmin(diff))
        chosen.append(int(cand[j]))
        used[cand[j]] = True
    return np.array(chosen)



def mvol_draws(r, target, P, nonP, rng, D_by_group, key_all, groups, dist_keep_fn, score_fn, ndraws, n_cells):
    """Post-hoc sensitivity (not pre-specified): choose |Q| so that the mean fraction of context records removed
    matches the real label-centred removal, then compute AUC(Q vs non-P non-Q)."""
    qmax = int(len(nonP) // 2)
    sizes = sorted({min(qmax, len(P) * k) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)} | {qmax})
    Dall = D_by_group[key_all]
    chosen, frac = sizes[-1], 0.0
    for sz in sizes:
        fr = []
        for _ in range(8):
            Q = rng.choice(nonP, size=sz, replace=False)
            fr.append(1 - float((Dall[Q, :].min(axis=0) > r).mean()) if Dall.shape[1] else 0.0)
        frac = float(np.mean(fr))
        chosen = sz
        if frac >= target:
            break
    aucs, rem = [], []
    for _ in range(ndraws):
        Q = rng.choice(nonP, size=chosen, replace=False)
        keep_q = {g: ((D_by_group[g][Q, :].min(axis=0) > r) if D_by_group[g].shape[1] else np.zeros(0, bool)) for g in groups}
        rem.append(1 - float(keep_q[key_all].mean()) if D_by_group[key_all].shape[1] else 0.0)
        scq = score_fn(dist_keep_fn(keep_q))
        mask = np.ones(n_cells, dtype=bool)
        mask[P] = False
        yq = np.zeros(n_cells, dtype=int)
        yq[Q] = 1
        aucs.append(fast_auc(yq[mask], scq[mask]))
    a = np.array(aucs)
    return {"Mvol_auc_mean": float(a.mean()), "Mvol_auc_q025": float(np.quantile(a, 0.025)),
            "Mvol_auc_q975": float(np.quantile(a, 0.975)), "Mvol_qsize": int(chosen),
            "Mvol_removed_fraction_all": float(np.mean(rem)), "Mvol_target_fraction": float(target),
            "Mvol_draws": int(len(a))}


# ------------------------------------------------------------------ LOSO ----
def loso_setup(state):
    rows = list(csv.DictReader(open(GRID_CSV, encoding="utf-8")))
    header = list(rows[0])
    cols = [c for c in header if c.startswith("distance_to_nongold_")]
    states_arr = np.array([r["state"] for r in rows])
    y_all = np.array([int(r["known_gold_positive"]) for r in rows])
    lat = np.array([float(r["latitude"]) for r in rows])
    lon = np.array([float(r["longitude"]) for r in rows])
    gold, context, context_all = read_mrds_by_state()
    group_of_col = {}
    for c in cols:
        if c == "distance_to_nongold_all_critical_km":
            group_of_col[c] = "all"
        else:
            group_of_col[c] = c[len("distance_to_nongold_"):-3]

    def recs(s, g):
        pts = context_all[s] if g == "all" else context[s][g]
        return np.asarray(pts, dtype=float).reshape(-1, 2)

    # distance matrices per state (cells of that state x records of that state), per group
    Dm = {}
    for s in STATES:
        idx = np.where(states_arr == s)[0]
        Dm[s] = {}
        for g in set(group_of_col.values()):
            r_ = recs(s, g)
            Dm[s][g] = dist_matrix(lat[idx], lon[idx], r_) if len(r_) else np.zeros((len(idx), 0), np.float32)
    return dict(rows=rows, cols=cols, states_arr=states_arr, y_all=y_all, lat=lat, lon=lon,
                gold=gold, group_of_col=group_of_col, Dm=Dm, recs=recs)


def loso_raw(dist_by_col, cols):
    blocks = []
    for c in cols:
        d = dist_by_col[c]
        for rad in RADII_KM:
            blocks.append(np.exp(-d / rad).reshape(-1, 1))
        blocks.append((1.0 / (1.0 + d)).reshape(-1, 1))
    return np.hstack(blocks)


def fit_models_loso(x, y, train_idx, seed):
    rng = np.random.default_rng(seed)
    pos, unl = train_idx[y[train_idx] == 1], train_idx[y[train_idx] == 0]
    models = []
    for _ in range(10):
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        models.append(train_logistic(x[fit], y[fit]))
    return models


def score_loso(models, x):
    return np.mean([predict(w, x) for w in models], axis=0)


def run_loso(state, draws, out):
    S = loso_setup(state)
    rows, cols = S["rows"], S["cols"]
    states_arr, y_all = S["states_arr"], S["y_all"]
    n = len(rows)
    # stored baseline features (guard against recomputation)
    x_ref, _ = build_features(rows, "M2_ngetf")
    stored = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    raw0 = loso_raw(stored, cols)
    mu, sd = raw0.mean(axis=0), raw0.std(axis=0)
    sd[sd == 0] = 1.0
    x0 = (raw0 - mu) / sd
    out["guard"]["x0_vs_build_max_abs_diff"] = float(np.abs(x0 - x_ref).max())
    t_idx = np.where(states_arr == state)[0]
    train_states = [s for s in STATES if s != state]
    train_idx = np.where(np.isin(states_arr, train_states))[0]
    models = {sd_: fit_models_loso(x0, y_all, train_idx, sd_) for sd_ in LOSO_SEEDS}
    allm = [m for sd_ in LOSO_SEEDS for m in models[sd_]]

    def score_test(dist_cols):
        raw = loso_raw(dist_cols, cols)
        xt = (raw - mu[None, :]) / sd[None, :]
        return np.mean([predict(w, xt) for w in allm], axis=0)

    y_t = y_all[t_idx]
    P = np.where(y_t == 1)[0]
    nonP = np.where(y_t == 0)[0]
    qsize = int(min(len(P), len(nonP) // 2))
    D = S["Dm"][state]
    gmap = S["group_of_col"]
    gold_pts = S["gold"][state]
    rec_gold = {g: (nearest_many(S["recs"](state, g)[:, 0], S["recs"](state, g)[:, 1], gold_pts)
                    if len(S["recs"](state, g)) else np.zeros(0)) for g in set(gmap.values())}
    blocks = blocks_for(S["lat"][t_idx], S["lon"][t_idx])
    pre_all = stored["distance_to_nongold_all_critical_km"][t_idx]
    out["setup"] = {"test_cells": int(len(t_idx)), "test_positive_cells": int(len(P)), "qsize": qsize,
                    "train_cells": int(len(train_idx)), "train_positive_cells": int(y_all[train_idx].sum()),
                    "n_blocks_50km": len(blocks),
                    "records_all_critical": int(len(S["recs"](state, 'all')))}
    # permutation null guard at r=0
    s0 = score_test({c: stored[c][t_idx] for c in cols})
    rng = np.random.default_rng(99)
    perm = [fast_auc(rng.permutation(y_t), s0) for _ in range(200)]
    out["guard"]["permutation_auc_mean"] = float(np.mean(perm))
    out["guard"]["permutation_auc_sd"] = float(np.std(perm))
    log(f"[{state}] cells {len(t_idx)} P {len(P)} nonP {len(nonP)} Q {qsize} blocks {len(blocks)} perm null {np.mean(perm):.3f}")

    def dist_with_keep(keep_by_group):
        d = {}
        for c in cols:
            g = gmap[c]
            d[c] = min_over(D[g], keep_by_group[g])
        return d

    for r in RADII:
        t0 = time.time()
        res = {"radius_km": r}
        # ---- R: real label-centred removal
        keep = {g: (rec_gold[g] > r) if r > 0 else None for g in set(gmap.values())}
        sc = score_test(dist_with_keep(keep))
        res["R_auc"] = fast_auc(y_t, sc)
        res["R_enr"] = enrichment(y_t, sc)
        ci, nb = block_boot_auc(y_t, sc, blocks, seed=11000 + r)
        res["R_auc_block_ci"] = ci
        nall = len(rec_gold["all"])
        res["R_removed_fraction_all"] = float(1 - (keep["all"].mean() if (r > 0 and nall) else 1.0))
        # ---- M and M2
        for tag, matched in (("M", False), ("M2", True)):
            aucs, rem = [], []
            rng = np.random.default_rng(5000 + r + (0 if not matched else 777))
            for _ in range(draws):
                Q = match_Q(rng, pre_all, P, nonP, qsize, matched)
                if r == 0:
                    keep_q = {g: None for g in set(gmap.values())}
                    rem.append(0.0)
                else:
                    keep_q = {}
                    for g in set(gmap.values()):
                        dq = D[g][Q, :].min(axis=0) if D[g].shape[1] else np.zeros(0)
                        keep_q[g] = dq > r
                    rem.append(float(1 - keep_q["all"].mean()) if D["all"].shape[1] else 0.0)
                scq = score_test(dist_with_keep(keep_q))
                mask = np.ones(len(t_idx), dtype=bool)
                mask[P] = False
                yq = np.zeros(len(t_idx), dtype=int)
                yq[Q] = 1
                aucs.append(fast_auc(yq[mask], scq[mask]))
            a = np.array(aucs)
            res[f"{tag}_auc_mean"] = float(a.mean())
            res[f"{tag}_auc_q025"] = float(np.quantile(a, 0.025))
            res[f"{tag}_auc_q975"] = float(np.quantile(a, 0.975))
            res[f"{tag}_removed_fraction_all"] = float(np.mean(rem))
            res[f"{tag}_draws"] = int(len(a))
        # ---- M_vol (post-hoc volume-matched sensitivity)
        if r > 0:
            res.update(mvol_draws(r, res["R_removed_fraction_all"], P, nonP, np.random.default_rng(8000 + r), D, "all",
                                  sorted(set(gmap.values())),
                                  lambda kq: {c: min_over(D[gmap[c]], kq[gmap[c]]) for c in cols}, score_test,
                                  max(50, draws // 2), len(t_idx)))
        else:
            res.update({"Mvol_auc_mean": res["M_auc_mean"], "Mvol_auc_q025": res["M_auc_q025"], "Mvol_auc_q975": res["M_auc_q975"],
                        "Mvol_qsize": qsize, "Mvol_removed_fraction_all": 0.0, "Mvol_target_fraction": 0.0, "Mvol_draws": res["M_draws"]})
        # ---- T1 (fixed model) and T2 (refit) truncation
        d_t = {c: trunc_min(D[gmap[c]], r) for c in cols}
        sc1 = score_test(d_t)
        res["T1_auc"] = fast_auc(y_t, sc1)
        res["T1_enr"] = enrichment(y_t, sc1)
        if r == 0:
            res["T2_auc"], res["T2_enr"] = res["T1_auc"], res["T1_enr"]
        else:
            dist_all = {c: np.empty(n) for c in cols}
            for s in STATES:
                idx = np.where(states_arr == s)[0]
                for c in cols:
                    dist_all[c][idx] = trunc_min(S["Dm"][s][gmap[c]], r)
            raw_t = loso_raw(dist_all, cols)
            mu2, sd2 = raw_t.mean(axis=0), raw_t.std(axis=0)
            sd2[sd2 == 0] = 1.0
            x2 = (raw_t - mu2) / sd2
            m2 = [m for sd_ in LOSO_SEEDS for m in fit_models_loso(x2, y_all, train_idx, sd_)]
            sc2 = np.mean([predict(w, x2[t_idx]) for w in m2], axis=0)
            res["T2_auc"] = fast_auc(y_t, sc2)
            res["T2_enr"] = enrichment(y_t, sc2)
        out["by_radius"].append(res)
        log(f"[{state}] r={r:3d} R {res['R_auc']:.3f} M {res['M_auc_mean']:.3f} [{res['M_auc_q025']:.3f},{res['M_auc_q975']:.3f}] "
            f"M2 {res['M2_auc_mean']:.3f} T1 {res['T1_auc']:.3f} T2 {res['T2_auc']:.3f} "
            f"rem R {res['R_removed_fraction_all']:.2f} M {res['M_removed_fraction_all']:.2f} Mvol {res['Mvol_auc_mean']:.3f} (q {res['Mvol_qsize']}, rem {res['Mvol_removed_fraction_all']:.2f}) ({time.time() - t0:.0f}s)")
    return out


# ------------------------------------------------------------------ BC ----
def bc_raw(rows_dists):
    """rows_dists: dict group -> distance array. Column order = GROUPS order."""
    blocks = []
    for g in BC_GROUPS:
        d = rows_dists[g]
        for rad in BC_RADII:
            blocks.append(np.exp(-d / rad).reshape(-1, 1))
        blocks.append((1.0 / (1.0 + d)).reshape(-1, 1))
    return np.hstack(blocks)


def fit_models_bc(x, y, train_idx, seed):
    rng = np.random.default_rng(seed)
    pos = train_idx[y[train_idx] == 1]
    background = train_idx[y[train_idx] == 0]
    models = []
    for _ in range(20):
        neg = rng.choice(background, size=min(len(pos), len(background)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        m = LogisticRegression(C=0.5, max_iter=3000, random_state=int(rng.integers(1_000_000)))
        m.fit(x[fit], y[fit])
        models.append(m)
    return models


def run_bc(draws, out):
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", WEST, west_gold, west_context)
    bc_rows = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west_rows])
    bl = np.array([[r["latitude"], r["longitude"]] for r in bc_rows])
    yw = np.array([int(r["known_gold_positive"]) for r in west_rows])
    yb = np.array([int(r["known_gold_positive"]) for r in bc_rows])
    # stored distances (as make_grid computed them)
    w_d = {g: np.array([r[f"distance_to_{g}_km"] for r in west_rows]) for g in BC_GROUPS}
    b_d = {g: np.array([r[f"distance_to_{g}_km"] for r in bc_rows]) for g in BC_GROUPS}
    raw_w = bc_raw(w_d)
    mu, sd = raw_w.mean(axis=0), raw_w.std(axis=0)
    sd[sd == 0] = 1.0
    xw = (raw_w - mu) / sd
    # feature check against the existing feature_map
    rows_all = west_rows + bc_rows
    x_ref, _ = bc_feature_map(rows_all, west_rows)
    xb0 = (bc_raw(b_d) - mu) / sd
    out["guard"]["x0_vs_feature_map_max_abs_diff"] = float(max(np.abs(x_ref[:len(west_rows)] - xw).max(),
                                                                  np.abs(x_ref[len(west_rows):] - xb0).max()))
    offsets = [off + 0 for off in BC_SEED_OFFSETS]
    train_idx = np.arange(len(west_rows))
    ally = np.concatenate([yw, yb])
    models = [m for off in offsets for m in fit_models_bc(xw, yw, train_idx, off)]

    def score_bc(dist_by_group):
        xb = (bc_raw(dist_by_group) - mu) / sd
        return np.mean([m.predict_proba(xb)[:, 1] for m in models], axis=0)

    Db = {g: dist_matrix(bl[:, 0], bl[:, 1], bc_context[g]) for g in BC_GROUPS}
    Dw = {g: dist_matrix(wl[:, 0], wl[:, 1], west_context[g]) for g in BC_GROUPS}
    P = np.where(yb == 1)[0]
    nonP = np.where(yb == 0)[0]
    qsize = int(min(len(P), len(nonP) // 2))
    blocks = blocks_for(bl[:, 0], bl[:, 1])
    pre_all = b_d["all_nongold"]
    # distance from each BC record to nearest BC gold point (label-centred removal)
    rec_gold = {g: (haversine(np.array([p[0] for p in bc_context[g]]), np.array([p[1] for p in bc_context[g]]), bc_gold)
                    if bc_context[g] else np.zeros(0)) for g in BC_GROUPS}
    out["setup"] = {"test_cells": int(len(bl)), "test_positive_cells": int(len(P)), "qsize": qsize,
                    "train_cells": int(len(west_rows)), "train_positive_cells": int(yw.sum()),
                    "n_blocks_50km": len(blocks), "records_all_nongold": int(len(bc_context["all_nongold"]))}
    s0 = score_bc(b_d)
    rng = np.random.default_rng(99)
    perm = [fast_auc(rng.permutation(yb), s0) for _ in range(200)]
    out["guard"]["permutation_auc_mean"] = float(np.mean(perm))
    out["guard"]["permutation_auc_sd"] = float(np.std(perm))
    log(f"[BC] cells {len(bl)} P {len(P)} Q {qsize} blocks {len(blocks)} perm null {np.mean(perm):.3f}")

    def dist_keep(keep_by_group):
        return {g: min_over(Db[g], keep_by_group[g]) for g in BC_GROUPS}

    for r in RADII:
        t0 = time.time()
        res = {"radius_km": r}
        keep = {g: ((rec_gold[g] > r) if (r > 0 and len(rec_gold[g])) else None) for g in BC_GROUPS}
        sc = score_bc(dist_keep(keep))
        res["R_auc"] = fast_auc(yb, sc)
        res["R_enr"] = enrichment(yb, sc)
        ci, nb = block_boot_auc(yb, sc, blocks, seed=12000 + r)
        res["R_auc_block_ci"] = ci
        res["R_removed_fraction_all"] = float(1 - keep["all_nongold"].mean()) if keep["all_nongold"] is not None else 0.0
        for tag, matched in (("M", False), ("M2", True)):
            aucs, rem = [], []
            rng = np.random.default_rng(6000 + r + (0 if not matched else 777))
            for _ in range(draws):
                Q = match_Q(rng, pre_all, P, nonP, qsize, matched)
                if r == 0:
                    keep_q = {g: None for g in BC_GROUPS}
                    rem.append(0.0)
                else:
                    keep_q = {g: ((Db[g][Q, :].min(axis=0) > r) if Db[g].shape[1] else np.zeros(0, bool)) for g in BC_GROUPS}
                    rem.append(float(1 - keep_q["all_nongold"].mean()))
                scq = score_bc(dist_keep(keep_q))
                mask = np.ones(len(bl), dtype=bool)
                mask[P] = False
                yq = np.zeros(len(bl), dtype=int)
                yq[Q] = 1
                aucs.append(fast_auc(yq[mask], scq[mask]))
            a = np.array(aucs)
            res[f"{tag}_auc_mean"] = float(a.mean())
            res[f"{tag}_auc_q025"] = float(np.quantile(a, 0.025))
            res[f"{tag}_auc_q975"] = float(np.quantile(a, 0.975))
            res[f"{tag}_removed_fraction_all"] = float(np.mean(rem))
            res[f"{tag}_draws"] = int(len(a))
        if r > 0:
            res.update(mvol_draws(r, res["R_removed_fraction_all"], P, nonP, np.random.default_rng(8500 + r), Db, "all_nongold",
                                  list(BC_GROUPS), dist_keep, score_bc, max(50, draws // 2), len(bl)))
        else:
            res.update({"Mvol_auc_mean": res["M_auc_mean"], "Mvol_auc_q025": res["M_auc_q025"], "Mvol_auc_q975": res["M_auc_q975"],
                        "Mvol_qsize": qsize, "Mvol_removed_fraction_all": 0.0, "Mvol_target_fraction": 0.0, "Mvol_draws": res["M_draws"]})
        d_t = {g: trunc_min(Db[g], r) for g in BC_GROUPS}
        sc1 = score_bc(d_t)
        res["T1_auc"] = fast_auc(yb, sc1)
        res["T1_enr"] = enrichment(yb, sc1)
        if r == 0:
            res["T2_auc"], res["T2_enr"] = res["T1_auc"], res["T1_enr"]
        else:
            dw_t = {g: trunc_min(Dw[g], r) for g in BC_GROUPS}
            raw_wt = bc_raw(dw_t)
            mu2, sd2 = raw_wt.mean(axis=0), raw_wt.std(axis=0)
            sd2[sd2 == 0] = 1.0
            xw2 = (raw_wt - mu2) / sd2
            m2 = [m for off in offsets for m in fit_models_bc(xw2, yw, train_idx, off)]
            xb2 = (bc_raw(d_t) - mu2) / sd2
            sc2 = np.mean([m.predict_proba(xb2)[:, 1] for m in m2], axis=0)
            res["T2_auc"] = fast_auc(yb, sc2)
            res["T2_enr"] = enrichment(yb, sc2)
        out["by_radius"].append(res)
        log(f"[BC] r={r:3d} R {res['R_auc']:.3f} M {res['M_auc_mean']:.3f} [{res['M_auc_q025']:.3f},{res['M_auc_q975']:.3f}] "
            f"M2 {res['M2_auc_mean']:.3f} T1 {res['T1_auc']:.3f} T2 {res['T2_auc']:.3f} "
            f"rem R {res['R_removed_fraction_all']:.2f} M {res['M_removed_fraction_all']:.2f} Mvol {res['Mvol_auc_mean']:.3f} (q {res['Mvol_qsize']}, rem {res['Mvol_removed_fraction_all']:.2f}) ({time.time() - t0:.0f}s)")

    # A1-path guard for BC (per-radius seeds, as A1 did) at r = 0, 25, 50
    a1 = {}
    for r in (0, 25, 50):
        ctx = bc_context if r == 0 else remove_near_gold(bc_context, bc_gold, float(r))[0]
        rows_use = west_rows + make_grid("British_Columbia_MINFILE", BC, bc_gold, ctx)
        x, _ = bc_feature_map(rows_use, west_rows)
        y = np.array([int(row["known_gold_positive"]) for row in rows_use])
        test_idx = np.arange(len(west_rows), len(rows_use))
        sc_a1 = bc_run_model(x, y, train_idx, test_idx, "ngetf", seed=BC_SEED_OFFSETS[0] + int(r))
        a1[str(r)] = float(fast_auc(y[test_idx], sc_a1))
    out["guard"]["bc_a1_path_auc"] = a1
    return out


# ------------------------------------------------------------------ driver ----
def run_domain(domain, draws):
    out = {"domain": domain, "draws": draws, "by_radius": [], "guard": {}}
    t0 = time.time()
    if domain == "British_Columbia":
        run_bc(draws, out)
    else:
        run_loso(domain, draws, out)
    out["elapsed_s"] = time.time() - t0
    (RESULTS / f"paper9_a1b_part_{domain}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"[{domain}] done in {out['elapsed_s'] / 60:.1f} min")


def evidence_range(aucs):
    base = aucs[0]
    half = (base + 0.5) / 2
    for r, a in zip(RADII, aucs):
        if r > 0 and a <= half:
            return r
    return None


def aggregate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = {d: json.loads((RESULTS / f"paper9_a1b_part_{d}.json").read_text(encoding="utf-8")) for d in DOMAINS}
    a1 = list(csv.DictReader(open(RESULTS / "paper9_a1_exclusion_vs_context_removal.csv", encoding="utf-8")))
    a1_idx = {(r["domain"], r["operation"], int(r["radius_km"])): r for r in a1}
    guard, rows_out = {"domains": {}}, []
    ok_all = True
    ev, rule1, rule2, rule2b = {}, {}, {}, {}
    for d in DOMAINS:
        p = parts[d]
        g = p["guard"]
        by = {x["radius_km"]: x for x in p["by_radius"]}
        a1_r0 = float(a1_idx[(d, "context_removal", 0)]["auc"])
        g["R_r0_vs_A1_seed_mean_diff"] = abs(by[0]["R_auc"] - a1_r0)
        g["R_r0_ok"] = bool(abs(by[0]["R_auc"] - a1_r0) <= 0.005)
        g["M_r0_auc"] = by[0]["M_auc_mean"]
        g["M_r0_ok"] = bool(abs(by[0]["M_auc_mean"] - 0.5) <= 0.03)
        g["permutation_ok"] = bool(abs(g["permutation_auc_mean"] - 0.5) <= 0.03)
        g["R_vs_A1_max_diff_r_gt0"] = float(max(abs(by[r]["R_auc"] - float(a1_idx[(d, "context_removal", r)]["auc"])) for r in RADII if r > 0))
        if d == "British_Columbia":
            exp = {"0": 0.9585, "25": 0.739, "50": 0.617}
            g["bc_a1_path_ok"] = bool(all(abs(g["bc_a1_path_auc"][k] - v) <= 0.005 for k, v in exp.items()))
        guard["domains"][d] = g
        for key in ("R_r0_ok", "M_r0_ok", "permutation_ok"):
            ok_all &= g[key]
        if d == "British_Columbia":
            ok_all &= g["bc_a1_path_ok"]
        for r in RADII:
            x = by[r]
            rows_out.append({
                "domain": d, "radius_km": r,
                "test_cells": p["setup"]["test_cells"], "test_positive_cells": p["setup"]["test_positive_cells"], "q_size": p["setup"]["qsize"],
                "R_auc": x["R_auc"], "R_auc_block_ci_low": x["R_auc_block_ci"][0], "R_auc_block_ci_high": x["R_auc_block_ci"][1],
                "R_top10_enrichment": x["R_enr"], "R_removed_fraction_all": x["R_removed_fraction_all"],
                "M_auc_mean": x["M_auc_mean"], "M_q025": x["M_auc_q025"], "M_q975": x["M_auc_q975"], "M_removed_fraction_all": x["M_removed_fraction_all"],
                "M2_auc_mean": x["M2_auc_mean"], "M2_q025": x["M2_auc_q025"], "M2_q975": x["M2_auc_q975"],
                "Mvol_auc_mean": x["Mvol_auc_mean"], "Mvol_q025": x["Mvol_auc_q025"], "Mvol_q975": x["Mvol_auc_q975"],
                "Mvol_qsize": x["Mvol_qsize"], "Mvol_removed_fraction_all": x["Mvol_removed_fraction_all"],
                "R_minus_R0": x["R_auc"] - by[0]["R_auc"], "M2_minus_M2_0": x["M2_auc_mean"] - by[0]["M2_auc_mean"],
                "Mvol_minus_Mvol_0": x["Mvol_auc_mean"] - by[0]["Mvol_auc_mean"],
                "E_R_minus_M": x["R_auc"] - x["M_auc_mean"], "E_R_minus_M2": x["R_auc"] - x["M2_auc_mean"],
                "T1_auc": x["T1_auc"], "T1_top10_enrichment": x["T1_enr"], "T2_auc": x["T2_auc"], "T2_top10_enrichment": x["T2_enr"],
                "m_draws": x["M_draws"],
            })
        ev[d] = {"T1": evidence_range([by[r]["T1_auc"] for r in RADII]), "T2": evidence_range([by[r]["T2_auc"] for r in RADII]),
                 "R": evidence_range([by[r]["R_auc"] for r in RADII])}
        rule1[d] = bool(all(by[r]["M_auc_mean"] < 0.45 for r in (25, 50, 75, 100)))
        rule2[d] = bool(all(by[r]["R_auc"] > by[r]["M_auc_q975"] for r in (25, 50)))
        rule2b[d] = bool(all(by[r]["R_auc"] > by[r]["M2_auc_q975"] for r in (25, 50)))
    guard["all_ok"] = bool(ok_all)
    (RESULTS / "paper9_a1b_guard.json").write_text(json.dumps(guard, indent=2), encoding="utf-8")
    with (RESULTS / "paper9_a1b_matched_removal_control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    n1, n2, n2b = sum(rule1.values()), sum(rule2.values()), sum(rule2b.values())
    verdict_artifact = "artifact confirmed" if n1 >= 3 else "artifact not confirmed by the pre-specified rule"
    verdict_evidence = "real evidence beyond the artifact" if n2 >= 3 else "not demonstrated"
    decision = {"rule1_artifact_domains": rule1, "rule1_n": n1, "rule2_evidence_domains": rule2, "rule2_n": n2,
                "rule2_with_M2_null_domains": rule2b, "rule2_with_M2_n": n2b,
                "verdict_artifact": verdict_artifact, "verdict_evidence": verdict_evidence,
                "evidence_range_km_halfway_to_chance": ev}
    (RESULTS / "paper9_a1b_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (RESULTS / "paper9_a1b_matched_removal_control.json").write_text(json.dumps({"radii_km": RADII, "parts": parts, "guard": guard, "decision": decision}, indent=2), encoding="utf-8")
    log("GUARD all_ok:", guard["all_ok"])
    log("DECISION:", json.dumps({k: decision[k] for k in ("rule1_n", "rule2_n", "rule2_with_M2_n", "verdict_artifact", "verdict_evidence")}))

    # figures
    FIGURES.mkdir(exist_ok=True)
    label = {d: d.replace("_", " ") for d in DOMAINS}
    def panel(fn, ylab, draw):
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
        for ax, d in zip(axes, DOMAINS):
            by = {x["radius_km"]: x for x in parts[d]["by_radius"]}
            draw(ax, by)
            ax.axhline(0.5, color="#777", ls=":", lw=1)
            ax.set_title(label[d]); ax.set_xlabel("radius r (km)"); ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylab)
        fig.tight_layout()
        fig.savefig(FIGURES / f"paper9_a1b_{fn}.pdf"); fig.savefig(FIGURES / f"paper9_a1b_{fn}.png", dpi=170)
        plt.close(fig)
    def dR(ax, by):
        ax.plot(RADII, [by[r]["R_auc"] for r in RADII], "o-", color="#176b87", label="R: label-centred removal (block-bootstrap 95% CI)")
        ax.fill_between(RADII, [by[r]["R_auc_block_ci"][0] for r in RADII], [by[r]["R_auc_block_ci"][1] for r in RADII], color="#176b87", alpha=0.18)
    panel("R", "held-out AUC", dR)
    def dM(ax, by):
        ax.plot(RADII, [by[r]["M_auc_mean"] for r in RADII], "s-", color="#c0392b", label="M mean")
        ax.fill_between(RADII, [by[r]["M_auc_q025"] for r in RADII], [by[r]["M_auc_q975"] for r in RADII], color="#c0392b", alpha=0.2)
        ax.plot(RADII, [by[r]["M2_auc_mean"] for r in RADII], "^--", color="#e08e0b", label="M2 mean")
        ax.plot(RADII, [by[r]["R_auc"] for r in RADII], "o-", color="#176b87", label="R")
    panel("M_band", "AUC (pseudo-positives for M)", dM)
    def dE(ax, by):
        ax.plot(RADII, [by[r]["R_auc"] - by[r]["M_auc_mean"] for r in RADII], "o-", color="#176b87", label="E = R - M mean")
        ax.fill_between(RADII, [by[r]["M_auc_q025"] - by[r]["M_auc_mean"] for r in RADII], [by[r]["M_auc_q975"] - by[r]["M_auc_mean"] for r in RADII], color="#999", alpha=0.3)
        ax.axhline(0, color="#777", lw=1)
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
    for ax, d in zip(axes, DOMAINS):
        dE(ax, {x["radius_km"]: x for x in parts[d]["by_radius"]})
        ax.set_title(label[d]); ax.set_xlabel("radius r (km)"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("excess AUC over matched-random null (grey band = null 95%)")
    fig.tight_layout(); fig.savefig(FIGURES / "paper9_a1b_E.pdf"); fig.savefig(FIGURES / "paper9_a1b_E.png", dpi=170); plt.close(fig)
    panel("T1", "held-out AUC, model fixed", lambda ax, by: ax.plot(RADII, [by[r]["T1_auc"] for r in RADII], "o-", color="#2e7d32"))
    panel("T2", "held-out AUC, model refitted", lambda ax, by: ax.plot(RADII, [by[r]["T2_auc"] for r in RADII], "o-", color="#6a1b9a"))
    log("figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.aggregate:
        aggregate()
    else:
        run_domain(a.domain, a.draws)
