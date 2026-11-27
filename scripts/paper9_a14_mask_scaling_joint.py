"""A14: coverage mask, training-only scaling and refit-aware (joint) intervals. Pre-spec: results/paper9_a14_PRESPEC.md."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
from paper9_a4a8_enrichment_blocks import block_ids, resamples, enr_ties, CRIT_COL  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import RESULTS, LOSO_SEEDS, STATES, BC_SEED_OFFSETS, STATE_BOX  # noqa: E402
from paper9_exact_gis_baseline_benchmark import predict  # noqa: E402
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile  # noqa: E402
from paper9_survey_effort_discriminator import load_split_points  # noqa: E402

RADII = [0, 5, 10, 25, 50, 75, 100]
OFFICIAL = "--official" in sys.argv
OUTFILE = "paper9_a14_official_results.json" if OFFICIAL else "paper9_a14_results.json"
import paper9_boundaries as BND  # noqa: E402
NJOINT = 300
# Hand-digitised outlines (lat, lon). Pacific coast north to south, then the US-Mexico border eastwards.
COAST = [(42.0, -124.21), (41.0, -124.12), (40.44, -124.41), (39.5, -123.78), (38.95, -123.73), (38.0, -123.02), (37.5, -122.50),
         (36.6, -121.90), (36.3, -121.90), (35.65, -121.28), (35.15, -120.75), (34.45, -120.47), (34.4, -119.7), (34.1, -119.1),
         (34.0, -118.5), (33.75, -118.4), (33.6, -117.9), (33.2, -117.4), (32.7, -117.25), (32.53, -117.12)]
BORDER = [(32.53, -117.12), (32.72, -114.72), (32.49, -114.81), (31.33, -111.07), (31.33, -108.0)]
US_LAND = [(43.5, -124.21)] + COAST + BORDER[1:] + [(43.5, -108.0)]
BC_POLY = [(49.0, -114.07), (49.6, -114.7), (50.6, -115.3), (51.3, -116.3), (52.1, -117.6), (52.9, -118.6), (53.4, -119.8), (53.8, -120.0),
           (60.0, -120.0), (60.0, -139.05), (59.8, -136.4), (59.45, -135.0), (58.9, -133.8), (58.0, -133.1), (57.0, -132.1), (56.1, -130.1),
           (55.3, -130.0), (54.7, -130.6), (54.3, -133.2), (51.9, -131.2), (50.8, -128.6), (49.4, -126.7), (48.3, -123.6), (48.4, -123.2),
           (49.0, -123.1)]


def log(*a):
    print(*a, flush=True)


def inside(lat, lon, poly):
    """Ray casting in (lon, lat)."""
    x, y_ = np.asarray(lon, float), np.asarray(lat, float)
    res = np.zeros(len(x), bool)
    n = len(poly)
    for i in range(n):
        y1, x1 = poly[i]
        y2, x2 = poly[(i + 1) % n]
        cond = ((y1 > y_) != (y2 > y_))
        xi = (x2 - x1) * (y_ - y1) / (y2 - y1 + 1e-15) + x1
        res ^= cond & (x < xi)
    return res


def scale(raw, rows_idx):
    mu, sd = raw[rows_idx].mean(axis=0), raw[rows_idx].std(axis=0)
    sd[sd == 0] = 1.0
    return (raw - mu) / sd


def q(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def test_block(y, m, bl, la, lo, seed):
    rs, nb = resamples(block_ids(la, lo, 100.0), seed)
    d = []
    for idx in rs:
        yy = y[idx]
        if 0 < yy.sum() < len(yy):
            d.append(b.fast_auc(yy, m[idx]) - b.fast_auc(yy, bl[idx]))
    return q(d), nb


def summary(y, m, bl, la, lo, seed):
    ci, nb = test_block(y, m, bl, la, lo, seed)
    return {"n": int(len(y)), "pos": int(y.sum()), "auc_model": b.fast_auc(y, m), "auc_baseline": b.fast_auc(y, bl),
            "enr_model": enr_ties(y, m, 0.10), "enr_baseline": enr_ties(y, bl, 0.10),
            "diff": b.fast_auc(y, m) - b.fast_auc(y, bl), "diff_ci_test": ci, "test_blocks": nb}


def joint(fit_score, train, test, y_test, bl_test, la_tr, lo_tr, la_te, lo_te, seed):
    rng = np.random.default_rng(seed)
    tid = block_ids(la_tr, lo_tr, 100.0)
    tu = np.unique(tid)
    tmem = {u: train[tid == u] for u in tu}
    eid = block_ids(la_te, lo_te, 100.0)
    eu, einv = np.unique(eid, return_inverse=True)
    emem = [np.where(einv == k)[0] for k in range(len(eu))]
    d = []
    for k in range(NJOINT):
        tr = np.concatenate([tmem[u] for u in rng.choice(tu, len(tu), replace=True)])
        sc = fit_score(tr)
        if sc is None:
            continue
        idx = np.concatenate([emem[i] for i in rng.integers(0, len(eu), len(eu))])
        yy = y_test[idx]
        if 0 < yy.sum() < len(yy):
            d.append(b.fast_auc(yy, sc[idx]) - b.fast_auc(yy, bl_test[idx]))
    return {"ci": q(d), "draws": len(d), "sd": float(np.std(d))}


def half_range(aucs):
    h = 0.5 + (aucs[0] - 0.5) / 2
    for i, r in enumerate(RADII[1:], 1):
        if aucs[i] <= h:
            return r
    return "not reached"


def main():
    t0 = time.time()
    out = {}
    S = b.loso_setup("Nevada")
    rows, cols, st, y, lat, lon, gmap, D = (S["rows"], S["cols"], S["states_arr"], S["y_all"], S["lat"], S["lon"], S["group_of_col"], S["Dm"])
    n = len(rows)
    nb_ = STATE_BOX["Nevada"]
    inbox = (st == "California") & (lat >= nb_["lat"][0]) & (lat <= nb_["lat"][1]) & (lon >= nb_["lon"][0]) & (lon <= nb_["lon"][1])
    land = BND.us_land(lat, lon) if OFFICIAL else inside(lat, lon, US_LAND)
    _, noncrit, _ = load_split_points()
    from paper9_a4a8_enrichment_blocks import nearest_beyond
    nc = nearest_beyond(lat, lon, noncrit, 0)
    sens = nc <= 50
    stored = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    dist = {0: stored}
    for r in RADII[1:]:
        dist[r] = {c: np.empty(n) for c in cols}
        for s in STATES:
            idx = np.where(st == s)[0]
            for c in cols:
                dist[r][c][idx] = b.trunc_min(D[s][gmap[c]], r)
    raw = {r: b.loso_raw(dist[r], cols) for r in RADII}
    base_all = -stored[CRIT_COL]
    allrows = np.arange(n)
    # effort index thirds for California (A3 definition)
    for si, state in enumerate(STATES):
        rec = {}
        own = (st == state) & ~inbox
        others = np.isin(st, [s for s in STATES if s != state]) & ~inbox
        settings = {"original": (None, "all"), "mask_only": (land, "all"), "scaling_only": (None, "train"),
                    "mask_scaling": (land, "train"), "sensmask_scaling": (sens, "train")}
        for name, (mask, sc_mode) in settings.items():
            mk = np.ones(n, bool) if mask is None else mask
            train = np.where(others & mk)[0]
            test = np.where(own & mk)[0]
            x = scale(raw[0], allrows if sc_mode == "all" else train)
            models = [m for s_ in LOSO_SEEDS for m in b.fit_models_loso(x, y, train, s_)]
            sc = np.mean([predict(w, x[test]) for w in models], axis=0)
            r_ = summary(y[test], sc, base_all[test], lat[test], lon[test], 80000 + 100 * si)
            r_["positives_lost_to_mask"] = int(y[own].sum() - y[test].sum())
            r_["cells_lost_to_mask"] = int(own.sum() - len(test))
            if name in ("mask_scaling", "sensmask_scaling", "scaling_only"):
                def fs(tr, _test=test):
                    xx = scale(raw[0], tr)
                    if y[tr].sum() < 5:
                        return None
                    ms = b.fit_models_loso(xx, y, tr, 818)
                    return np.mean([predict(w, xx[_test]) for w in ms], axis=0)
                r_["joint"] = joint(fs, train, test, y[test], base_all[test], lat[train], lon[train], lat[test], lon[test], 81000 + 100 * si)
            rec[name] = r_
            log(state, name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()}, default=float))
        # truncation under mask + scaling
        train = np.where(others & land)[0]
        test = np.where(own & land)[0]
        tm, tb, tci = [], [], []
        for r in RADII:
            x = scale(raw[r], train)
            models = [m for s_ in LOSO_SEEDS for m in b.fit_models_loso(x, y, train, s_)]
            sc = np.mean([predict(w, x[test]) for w in models], axis=0)
            bl = -dist[r][CRIT_COL][test]
            tm.append(b.fast_auc(y[test], sc))
            tb.append(b.fast_auc(y[test], bl))
            tci.append(test_block(y[test], sc, bl, lat[test], lon[test], 82000 + r)[0])
        rec["truncation"] = {"radii": RADII, "auc_model": tm, "auc_baseline": tb, "diff_ci_test": tci, "half_range_model": half_range(tm), "half_range_baseline": half_range(tb)}
        log(state, "truncation", [round(v, 3) for v in tm], [round(v, 3) for v in tb], rec["truncation"]["half_range_model"])
        out[state] = rec
        (RESULTS / OUTFILE).write_text(json.dumps(out, default=float))
        log(f"-- {state} done {time.time() - t0:.0f}s")

    # California: lowest effort third uncovered share (A3 index)
    _, cnt = None, {}
    from paper9_survey_effort_discriminator import nearest_and_counts
    _, cnt = nearest_and_counts(rows, noncrit, [10, 25, 50])
    for state in STATES:
        test = np.where((st == state) & ~inbox)[0]
        idx = np.column_stack([np.log1p(cnt[r][test]) for r in (10, 25, 50)])
        idx = ((idx - idx.mean(0)) / (idx.std(0) + 1e-9)).mean(1)
        low = np.argsort(idx, kind="stable")[: len(test) // 3 + (1 if len(test) % 3 else 0)]
        out[state]["lowest_effort_third_uncovered_share"] = float((~land[test][low]).mean())
        log(state, "lowest effort third uncovered share", out[state]["lowest_effort_third_uncovered_share"])

    # British Columbia
    west_gold, west_context = b.read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west = make_grid("Western_US_MRDS", b.WEST, west_gold, west_context)
    bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west])
    bl_ = np.array([[r["latitude"], r["longitude"]] for r in bc])
    yw = np.array([int(r["known_gold_positive"]) for r in west])
    yb = np.array([int(r["known_gold_positive"]) for r in bc])
    Db = {g: b.dist_matrix(bl_[:, 0], bl_[:, 1], bc_context[g]) for g in b.BC_GROUPS}
    Dw = {g: b.dist_matrix(wl[:, 0], wl[:, 1], west_context[g]) for g in b.BC_GROUPS}
    wland = BND.us_land(wl[:, 0], wl[:, 1]) if OFFICIAL else inside(wl[:, 0], wl[:, 1], US_LAND + [])
    # the western box reaches 42.5 N and -124.8 W: reuse the land outline (it extends to 43.5 N)
    bpoly = BND.bc_province(bl_[:, 0], bl_[:, 1]) if OFFICIAL else inside(bl_[:, 0], bl_[:, 1], BC_POLY)
    wd0 = {g: np.array([r[f"distance_to_{g}_km"] for r in west]) for g in b.BC_GROUPS}
    bd0 = {g: np.array([r[f"distance_to_{g}_km"] for r in bc]) for g in b.BC_GROUPS}
    bsens = bd0["all_nongold"] <= 50
    rec = {"west_cells_covered": int(wland.sum()), "west_cells": int(len(west)), "bc_cells_in_outline": int(bpoly.sum()),
           "bc_positives_outside_outline": int(yb[~bpoly].sum())}

    def bc_fit(xw, tr, offs):
        return [m for off in offs for m in b.fit_models_bc(xw, yw, tr, off)]

    def run(wmask, bmask, wd, bd, offs=BC_SEED_OFFSETS):
        tr = np.where(wmask)[0]
        rw, rb = b.bc_raw(wd), b.bc_raw(bd)
        mu, sd = rw[tr].mean(axis=0), rw[tr].std(axis=0)
        sd[sd == 0] = 1.0
        ms = bc_fit((rw - mu) / sd, tr, offs)
        te = np.where(bmask)[0]
        return te, np.mean([m.predict_proba(((rb - mu) / sd)[te])[:, 1] for m in ms], axis=0)

    allw, allb = np.ones(len(west), bool), np.ones(len(bc), bool)
    for name, (wm, bm) in {"original": (allw, allb), "mask_scaling": (wland, bpoly), "sensmask_scaling": (wland, bsens)}.items():
        te, sc = run(wm, bm, wd0, bd0)
        base = -bd0["all_nongold"][te]
        r_ = summary(yb[te], sc, base, bl_[te, 0], bl_[te, 1], 85000)
        if name != "original":
            rw, rb = b.bc_raw(wd0), b.bc_raw(bd0)
            trn = np.where(wm)[0]

            def fs(tr, _te=te):
                mu, sd = rw[tr].mean(axis=0), rw[tr].std(axis=0)
                sd[sd == 0] = 1.0
                if yw[tr].sum() < 5 or yw[tr].sum() == len(tr):
                    return None
                ms = b.fit_models_bc((rw - mu) / sd, yw, tr, BC_SEED_OFFSETS[0])
                return np.mean([m.predict_proba(((rb - mu) / sd)[_te])[:, 1] for m in ms], axis=0)
            r_["joint"] = joint(fs, trn, te, yb[te], base, wl[trn, 0], wl[trn, 1], bl_[te, 0], bl_[te, 1], 86000)
        rec[name] = r_
        log("British_Columbia", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()}, default=float))
    tm, tb, tci = [], [], []
    for r in RADII:
        wd = wd0 if r == 0 else {g: b.trunc_min(Dw[g], r) for g in b.BC_GROUPS}
        bd = bd0 if r == 0 else {g: b.trunc_min(Db[g], r) for g in b.BC_GROUPS}
        te, sc = run(wland, bpoly, wd, bd)
        base = -bd["all_nongold"][te]
        tm.append(b.fast_auc(yb[te], sc))
        tb.append(b.fast_auc(yb[te], base))
        tci.append(test_block(yb[te], sc, base, bl_[te, 0], bl_[te, 1], 87000 + r)[0])
    rec["truncation"] = {"radii": RADII, "auc_model": tm, "auc_baseline": tb, "diff_ci_test": tci, "half_range_model": half_range(tm), "half_range_baseline": half_range(tb)}
    log("British_Columbia truncation", [round(v, 3) for v in tm], [round(v, 3) for v in tb], rec["truncation"]["half_range_model"])
    out["British_Columbia"] = rec
    # rule
    dec = {}
    for setting in ("mask_scaling", "sensmask_scaling"):
        dec[setting] = {dm: bool(out[dm][setting]["joint"]["ci"][0] > 0) for dm in out}
        dec[setting + "_count"] = int(sum(dec[setting].values()))
    guard = {dm: bool(abs(out[dm]["original"]["auc_model"] - v) <= 0.002) for dm, v in
             {"Nevada": 0.7719, "Arizona": 0.8544, "California": 0.8750, "Utah": 0.8943, "British_Columbia": 0.9584}.items()}
    out["decision"] = {"rule": dec, "guard": guard, "guard_all_ok": all(guard.values())}
    (RESULTS / OUTFILE).write_text(json.dumps(out, default=float))
    log("DECISION", json.dumps(out["decision"]))
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
