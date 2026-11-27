"""A4 + A8: top-fraction enrichment, cell-centred truncation and spatial-block intervals.
Pre-spec: results/paper9_a4a8_PRESPEC.md. Imports from earlier scripts; nothing existing is modified."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import RESULTS, LOSO_SEEDS, STATES, BC_SEED_OFFSETS, STATE_BOX  # noqa: E402
from paper9_exact_gis_baseline_benchmark import predict  # noqa: E402
from paper9_exploration_bias_control import build as build_features  # noqa: E402
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile  # noqa: E402
from paper9_survey_effort_discriminator import load_split_points  # noqa: E402

RADII_T = [0, 25, 50]
NBOOT = 2000
FRACS = [0.01, 0.05, 0.10]
V1 = {"Nevada": 0.7719, "Arizona": 0.8544, "California": 0.8750, "Utah": 0.8943}
CRIT_COL = "distance_to_nongold_all_critical_km"


def log(*a):
    print(*a, flush=True)


def enr_ties(y, s, frac):
    """Top-fraction enrichment; ties at the cut share the remaining places proportionally."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    k = max(1, round(len(y) * frac))
    cut = np.partition(s, len(s) - k)[len(s) - k]
    above = s > cut
    tied = s == cut
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    base = y.mean()
    return float(hits / k / base) if base > 0 else float("nan")


def metrics(y, s):
    return [b.fast_auc(y, s)] + [enr_ties(y, s, f) for f in FRACS]


def block_ids(lat, lon, size):
    lat0 = np.radians(np.mean(lat))
    x = np.radians(lon) * np.cos(lat0) * 6371.0
    yy = np.radians(lat) * 6371.0
    return np.floor(x / size).astype(int) * 100000 + np.floor(yy / size).astype(int)


def resamples(ids, seed):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(ids, return_inverse=True)
    mem = [np.where(inv == k)[0] for k in range(len(uniq))]
    n = len(uniq)
    return [np.concatenate([mem[i] for i in rng.integers(0, n, n)]) for _ in range(NBOOT)], n


def intervals(y, scores, lat, lon, seed, pairs):
    """scores: dict key -> score vector. Returns point values, intervals per scheme, paired differences."""
    keys = list(scores)
    point = {k: metrics(y, scores[k]) for k in keys}
    schemes = {"block100": block_ids(lat, lon, 100.0), "block200": block_ids(lat, lon, 200.0), "cell": np.arange(len(y))}
    out = {"point": point, "ci": {}, "diff": {}, "n_blocks": {}}
    for si, (name, ids) in enumerate(schemes.items()):
        rs, nb = resamples(ids, seed + si)
        out["n_blocks"][name] = nb
        draws = {k: [] for k in keys}
        for idx in rs:
            yy = y[idx]
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            for k in keys:
                draws[k].append(metrics(yy, scores[k][idx]))
        arr = {k: np.array(v) for k, v in draws.items()}
        out["ci"][name] = {k: np.quantile(arr[k], [0.025, 0.975], axis=0).T.tolist() for k in keys}
        for a, c in pairs:
            if a in arr and c in arr:
                d = arr[a] - arr[c]
                out["diff"].setdefault(f"{a} - {c}", {})[name] = {
                    "point": (np.array(point[a]) - np.array(point[c])).tolist(),
                    "ci": np.quantile(d, [0.025, 0.975], axis=0).T.tolist()}
    return out


def nearest_beyond(lat, lon, pts, r, chunk=400):
    """Nearest record strictly farther than r km (r = 0: nearest record), per cell; 9999 if none."""
    out = np.full(len(lat), 9999.0)
    for s in range(0, len(lat), chunk):
        D = b.dist_matrix(lat[s:s + chunk], lon[s:s + chunk], pts)
        out[s:s + chunk] = b.trunc_min(D, r)
    return out


def std_fit(raw):
    mu, sd = raw.mean(axis=0), raw.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def fit_score(x_train_all, x_test, y_all, train_idx):
    models = [m for s in LOSO_SEEDS for m in b.fit_models_loso(x_train_all, y_all, train_idx, s)]
    return np.mean([predict(w, x_test) for w in models], axis=0)


def run_loso(out, guard):
    S = b.loso_setup("Nevada")
    rows, cols, st, y, lat, lon, gmap, D = (S["rows"], S["cols"], S["states_arr"], S["y_all"], S["lat"], S["lon"],
                                             S["group_of_col"], S["Dm"])
    n = len(rows)
    nb = STATE_BOX["Nevada"]
    inbox = (st == "California") & (lat >= nb["lat"][0]) & (lat <= nb["lat"][1]) & (lon >= nb["lon"][0]) & (lon <= nb["lon"][1])
    _, noncrit, _ = load_split_points()
    stored = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    dist = {}
    nc = {}
    for r in RADII_T:
        if r == 0:
            dist[r] = stored
        else:
            dist[r] = {c: np.empty(n) for c in cols}
            for s in STATES:
                idx = np.where(st == s)[0]
                for c in cols:
                    dist[r][c][idx] = b.trunc_min(D[s][gmap[c]], r)
        nc[r] = nearest_beyond(lat, lon, noncrit, r)
        log(f"distances ready r={r}")

    def raw_for(model, r):
        if model == "M2":
            return b.loso_raw(dist[r], cols)
        if model == "M1":
            return b.loso_raw({CRIT_COL: dist[r][CRIT_COL]}, [CRIT_COL])
        return b.loso_raw({CRIT_COL: nc[r]}, [CRIT_COL])  # NC: same kernels, non-critical distance

    x0m0, _ = build_features(rows, "M0_coordinates")
    x0m3, _ = build_features(rows, "M3_full")
    for si, state in enumerate(STATES):
        t0 = time.time()
        train_states = [s for s in STATES if s != state]
        train_orig = np.where(np.isin(st, train_states))[0]
        train = np.where(np.isin(st, train_states) & ~inbox)[0]
        test = np.where((st == state) & ~inbox)[0]
        test_orig = np.where(st == state)[0]
        scores = {}
        scores["M0|0|T1"] = fit_score(x0m0, x0m0[test], y, train)
        scores["M3|0|T1"] = fit_score(x0m3, x0m3[test], y, train)
        for model in ("M1", "M2", "NC"):
            raw0 = raw_for(model, 0)
            mu, sd = std_fit(raw0)
            x0 = (raw0 - mu) / sd
            base_models = [m for s in LOSO_SEEDS for m in b.fit_models_loso(x0, y, train, s)]
            for r in RADII_T:
                raw = raw_for(model, r)
                xt = (raw[test] - mu) / sd
                scores[f"{model}|{r}|T1"] = np.mean([predict(w, xt) for w in base_models], axis=0)
                if r > 0:
                    mu2, sd2 = std_fit(raw)
                    x2 = (raw - mu2) / sd2
                    scores[f"{model}|{r}|T2"] = fit_score(x2, x2[test], y, train)
            if model == "M2":
                # guard: original (not de-duplicated) folds, r = 25
                m_orig = [m for s in LOSO_SEEDS for m in b.fit_models_loso(x0, y, train_orig, s)]
                raw25 = raw_for("M2", 25)
                g1 = b.fast_auc(y[test_orig], np.mean([predict(w, (raw25[test_orig] - mu) / sd) for w in m_orig], axis=0))
                mu2, sd2 = std_fit(raw25)
                x2 = (raw25 - mu2) / sd2
                g2 = b.fast_auc(y[test_orig], fit_score(x2, x2[test_orig], y, train_orig))
                guard[f"{state}_orig_T1_25"], guard[f"{state}_orig_T2_25"] = g1, g2
        for r in RADII_T:
            scores[f"B1|{r}|T1"] = -dist[r][CRIT_COL][test]
        guard[f"{state}_M2_r0"] = b.fast_auc(y[test], scores["M2|0|T1"])
        pairs = [("M2|0|T1", "B1|0|T1"), ("M2|0|T1", "M1|0|T1"), ("M2|0|T1", "NC|0|T1")]
        for r in (25, 50):
            for tag in ("T1", "T2"):
                pairs.append((f"M2|{r}|{tag}", f"B1|{r}|T1"))
        res = intervals(y[test], scores, lat[test], lon[test], 40000 + 100 * si, pairs)
        res.update({"test_cells": int(len(test)), "test_positives": int(y[test].sum()), "train_cells": int(len(train))})
        out[state] = res
        log(f"{state} done ({time.time() - t0:.0f}s); M2 r0 AUC {guard[f'{state}_M2_r0']:.4f}; "
            f"guard orig T1/T2 25: {guard[f'{state}_orig_T1_25']:.4f} {guard[f'{state}_orig_T2_25']:.4f}")


def run_bc(out, guard):
    west_gold, west_context = b.read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west = make_grid("Western_US_MRDS", b.WEST, west_gold, west_context)
    bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west])
    bl = np.array([[r["latitude"], r["longitude"]] for r in bc])
    yw = np.array([int(r["known_gold_positive"]) for r in west])
    yb = np.array([int(r["known_gold_positive"]) for r in bc])
    groups = b.BC_GROUPS
    dist = {}
    Db = {g: b.dist_matrix(bl[:, 0], bl[:, 1], bc_context[g]) for g in groups}
    Dw = {g: b.dist_matrix(wl[:, 0], wl[:, 1], west_context[g]) for g in groups}
    stored_w = {g: np.array([r[f"distance_to_{g}_km"] for r in west]) for g in groups}
    stored_b = {g: np.array([r[f"distance_to_{g}_km"] for r in bc]) for g in groups}
    for r in RADII_T:
        if r == 0:
            dist[r] = (stored_w, stored_b)
        else:
            dist[r] = ({g: b.trunc_min(Dw[g], r) for g in groups}, {g: b.trunc_min(Db[g], r) for g in groups})
    train = np.arange(len(west))

    def maxent_models(x, seed_offsets):
        out_m = []
        for off in seed_offsets:
            rng = np.random.default_rng(off)
            pos, back = train[yw[train] == 1], train[yw[train] == 0]
            for _ in range(20):
                neg = rng.choice(back, size=min(len(pos), len(back)), replace=False)
                fit = np.concatenate([pos, neg])
                rng.shuffle(fit)
                m = LogisticRegression(C=0.2, max_iter=3000, random_state=int(rng.integers(1_000_000)))
                m.fit(x[fit][:, ::6], yw[fit])
                out_m.append(m)
        return out_m

    def ngetf_models(x, seed_offsets):
        return [m for off in seed_offsets for m in b.fit_models_bc(x, yw, train, off)]

    scores = {}
    mu, sd = std_fit(b.bc_raw(dist[0][0]))
    x0 = (b.bc_raw(dist[0][0]) - mu) / sd
    base = {"NGETF": (ngetf_models(x0, BC_SEED_OFFSETS), 1), "MaxEnt": (maxent_models(x0, BC_SEED_OFFSETS), 6)}
    for name, (models, step) in base.items():
        for r in RADII_T:
            xt = (b.bc_raw(dist[r][1]) - mu) / sd
            scores[f"{name}|{r}|T1"] = np.mean([m.predict_proba(xt[:, ::step])[:, 1] for m in models], axis=0)
            if r > 0:
                raw_w = b.bc_raw(dist[r][0])
                mu2, sd2 = std_fit(raw_w)
                x2 = (raw_w - mu2) / sd2
                xt2 = (b.bc_raw(dist[r][1]) - mu2) / sd2
                m2 = (ngetf_models if name == "NGETF" else maxent_models)(x2, BC_SEED_OFFSETS)
                scores[f"{name}|{r}|T2"] = np.mean([m.predict_proba(xt2[:, ::step])[:, 1] for m in m2], axis=0)
    for r in RADII_T:
        scores[f"B1|{r}|T1"] = -dist[r][1]["all_nongold"]
    guard["BC_NGETF_r0"] = b.fast_auc(yb, scores["NGETF|0|T1"])
    guard["BC_NGETF_T1_25"] = b.fast_auc(yb, scores["NGETF|25|T1"])
    pairs = [("NGETF|0|T1", "B1|0|T1"), ("NGETF|0|T1", "MaxEnt|0|T1")]
    for r in (25, 50):
        for tag in ("T1", "T2"):
            pairs.append((f"NGETF|{r}|{tag}", f"B1|{r}|T1"))
    res = intervals(yb, scores, bl[:, 0], bl[:, 1], 45000, pairs)
    res.update({"test_cells": int(len(yb)), "test_positives": int(yb.sum()), "train_cells": int(len(west))})
    out["British_Columbia"] = res
    log(f"BC done; NGETF r0 {guard['BC_NGETF_r0']:.4f} T1_25 {guard['BC_NGETF_T1_25']:.4f}")


def main():
    t0 = time.time()
    out, guard = {}, {}
    run_loso(out, guard)
    run_bc(out, guard)
    # guards
    a1b = {}
    for dm in STATES + ["British_Columbia"]:
        part = json.loads((RESULTS / f"paper9_a1b_part_{dm}.json").read_text())
        a1b[dm] = {x["radius_km"]: x for x in part["by_radius"]}
    checks = {}
    for s in STATES:
        checks[f"{s}_V1"] = abs(guard[f"{s}_M2_r0"] - V1[s]) <= 0.002
        checks[f"{s}_T1"] = abs(guard[f"{s}_orig_T1_25"] - a1b[s][25]["T1_auc"]) <= 0.003
        checks[f"{s}_T2"] = abs(guard[f"{s}_orig_T2_25"] - a1b[s][25]["T2_auc"]) <= 0.003
    checks["BC_r0"] = abs(guard["BC_NGETF_r0"] - a1b["British_Columbia"][0]["T1_auc"]) <= 0.003
    checks["BC_T1"] = abs(guard["BC_NGETF_T1_25"] - a1b["British_Columbia"][25]["T1_auc"]) <= 0.003
    # decision rules
    rule1, rule2 = {}, {}
    for dm, res in out.items():
        m = "NGETF" if dm == "British_Columbia" else "M2"
        d = res["diff"][f"{m}|0|T1 - B1|0|T1"]["block100"]
        rule1[dm] = bool(d["ci"][0][0] > 0)
        rule2[dm] = {f"{tag}_{r}": bool(res["ci"]["block100"][f"{m}|{r}|{tag}"][3][0] > 1) for r in (25, 50) for tag in ("T1", "T2")}
    bc_low = out["British_Columbia"]["ci"]["block200"]["NGETF|0|T1"][0][0]
    dec = {"rule1_domains": rule1, "rule1_supported": sum(rule1.values()) >= 3,
           "rule2_domains": rule2, "rule2_survives_25": sum(v["T1_25"] for v in rule2.values()) >= 3,
           "rule3_bc_lower200": bc_low, "rule3_bc_stable": bool(bc_low > 0.90),
           "guard_values": guard, "guard_checks": checks, "guard_all_ok": all(checks.values())}
    (RESULTS / "paper9_a4a8_results.json").write_text(json.dumps({"domains": out, "decision": dec}, default=float))
    with open(RESULTS / "paper9_a4a8_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "model", "radius_km", "variant", "metric", "value", "lo100", "hi100", "lo200", "hi200", "lo_cell", "hi_cell"])
        for dm, res in out.items():
            for key, vals in res["point"].items():
                model, r, tag = key.split("|")
                for i, name in enumerate(["auc", "enr_top1", "enr_top5", "enr_top10"]):
                    w.writerow([dm, model, r, tag, name, vals[i]] + [q for sch in ("block100", "block200", "cell") for q in res["ci"][sch][key][i]])
    log("DECISION", json.dumps({k: dec[k] for k in dec if k != "guard_values"}, default=float))
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
