"""A11: refitted cell-centred truncation curves on de-duplicated folds. Pre-spec: results/paper9_a11_PRESPEC.md."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b  # noqa: E402
from paper9_a4a8_enrichment_blocks import block_ids, resamples, enr_ties, std_fit, fit_score, CRIT_COL  # noqa: E402
from paper9_a1_exclusion_vs_context_removal import RESULTS, FIGURES, STATES, BC_SEED_OFFSETS, STATE_BOX  # noqa: E402
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile  # noqa: E402

RADII = [0, 5, 10, 25, 50, 75, 100]
V1 = {"Nevada": 0.7719, "Arizona": 0.8544, "California": 0.8750, "Utah": 0.8943}
VARIO = {"Nevada": [179, 227], "Arizona": [221], "California": [132, 174], "Utah": [25, 26], "British_Columbia": [525]}


def log(*a):
    print(*a, flush=True)


def evidence_range(aucs):
    half = 0.5 + (aucs[0] - 0.5) / 2
    for i, r in enumerate(RADII[1:], 1):
        if aucs[i] <= half:
            return i
    return len(RADII)  # not reached


def label(i):
    return "not reached" if i == len(RADII) else RADII[i]


def summarize(y, m2, b1, lat, lon, seed):
    out = {"auc_m2": [b.fast_auc(y, m2[r]) for r in RADII], "auc_b1": [b.fast_auc(y, b1[r]) for r in RADII],
           "enr_m2": [enr_ties(y, m2[r], 0.10) for r in RADII], "enr_b1": [enr_ties(y, b1[r], 0.10) for r in RADII]}
    out["range_m2"] = evidence_range(out["auc_m2"])
    out["range_b1"] = evidence_range(out["auc_b1"])
    for si, (name, size) in enumerate((("block100", 100.0), ("block200", 200.0))):
        rs, nb = resamples(block_ids(lat, lon, size), seed + si)
        am, ab, em, eb, rm, rb = [], [], [], [], [], []
        for idx in rs:
            yy = y[idx]
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            a = [b.fast_auc(yy, m2[r][idx]) for r in RADII]
            c = [b.fast_auc(yy, b1[r][idx]) for r in RADII]
            am.append(a)
            ab.append(c)
            em.append([enr_ties(yy, m2[r][idx], 0.10) for r in RADII])
            eb.append([enr_ties(yy, b1[r][idx], 0.10) for r in RADII])
            rm.append(evidence_range(a))
            rb.append(evidence_range(c))
        am, ab, em, eb, rm, rb = map(np.array, (am, ab, em, eb, rm, rb))
        q = lambda v: np.quantile(v, [0.025, 0.975], axis=0).T.tolist()
        out[name] = {"auc_m2": q(am), "auc_b1": q(ab), "diff": q(am - ab), "enr_m2": q(em), "enr_b1": q(eb), "n_blocks": nb,
                     "range_m2_share": {str(label(k)): float((rm == k).mean()) for k in sorted(set(rm.tolist()))},
                     "range_m2_within_one_step": float((np.abs(rm - out["range_m2"]) <= 1).mean()),
                     "range_b1_within_one_step": float((np.abs(rb - out["range_b1"]) <= 1).mean())}
    return out


def main():
    out, guard = {}, {}
    old = json.loads((RESULTS / "paper9_a4a8_results.json").read_text())["domains"]
    S = b.loso_setup("Nevada")
    rows, cols, st, y, lat, lon, gmap, D = (S["rows"], S["cols"], S["states_arr"], S["y_all"], S["lat"], S["lon"],
                                             S["group_of_col"], S["Dm"])
    n = len(rows)
    nb = STATE_BOX["Nevada"]
    inbox = (st == "California") & (lat >= nb["lat"][0]) & (lat <= nb["lat"][1]) & (lon >= nb["lon"][0]) & (lon <= nb["lon"][1])
    stored = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    dist = {0: stored}
    for r in RADII[1:]:
        dist[r] = {c: np.empty(n) for c in cols}
        for s in STATES:
            idx = np.where(st == s)[0]
            for c in cols:
                dist[r][c][idx] = b.trunc_min(D[s][gmap[c]], r)
        log("distances", r)
    X = {}
    for r in RADII:
        raw = b.loso_raw(dist[r], cols)
        mu, sd = std_fit(raw)
        X[r] = (raw - mu) / sd
    for si, state in enumerate(STATES):
        train = np.where(np.isin(st, [s for s in STATES if s != state]) & ~inbox)[0]
        test = np.where((st == state) & ~inbox)[0]
        m2 = {r: fit_score(X[r], X[r][test], y, train) for r in RADII}
        b1 = {r: -dist[r][CRIT_COL][test] for r in RADII}
        out[state] = summarize(y[test], m2, b1, lat[test], lon[test], 50000 + 100 * si)
        log(state, "done")
    # British Columbia
    west_gold, west_context = b.read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west = make_grid("Western_US_MRDS", b.WEST, west_gold, west_context)
    bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west])
    bl = np.array([[r["latitude"], r["longitude"]] for r in bc])
    yw = np.array([int(r["known_gold_positive"]) for r in west])
    yb = np.array([int(r["known_gold_positive"]) for r in bc])
    Db = {g: b.dist_matrix(bl[:, 0], bl[:, 1], bc_context[g]) for g in b.BC_GROUPS}
    Dw = {g: b.dist_matrix(wl[:, 0], wl[:, 1], west_context[g]) for g in b.BC_GROUPS}
    m2, b1 = {}, {}
    train = np.arange(len(west))
    for r in RADII:
        if r == 0:
            dw = {g: np.array([x[f"distance_to_{g}_km"] for x in west]) for g in b.BC_GROUPS}
            db = {g: np.array([x[f"distance_to_{g}_km"] for x in bc]) for g in b.BC_GROUPS}
        else:
            dw = {g: b.trunc_min(Dw[g], r) for g in b.BC_GROUPS}
            db = {g: b.trunc_min(Db[g], r) for g in b.BC_GROUPS}
        mu, sd = std_fit(b.bc_raw(dw))
        xw, xb = (b.bc_raw(dw) - mu) / sd, (b.bc_raw(db) - mu) / sd
        ms = [m for off in BC_SEED_OFFSETS for m in b.fit_models_bc(xw, yw, train, off)]
        m2[r] = np.mean([m.predict_proba(xb)[:, 1] for m in ms], axis=0)
        b1[r] = -db["all_nongold"]
        log("BC r", r)
    out["British_Columbia"] = summarize(yb, m2, b1, bl[:, 0], bl[:, 1], 55000)
    # guards
    for dm in out:
        auc = out[dm]["auc_m2"]
        key = "NGETF" if dm == "British_Columbia" else "M2"
        ref0 = V1.get(dm, 0.9584)
        guard[f"{dm}_r0"] = bool(abs(auc[0] - ref0) <= 0.002)
        for r in (25, 50):
            guard[f"{dm}_r{r}"] = bool(abs(auc[RADII.index(r)] - old[dm]["point"][f"{key}|{r}|T2"][0]) <= 0.001)
    # rules
    dec = {}
    for dm, o in out.items():
        i = o["range_m2"]
        reportable = o["block100"]["range_m2_within_one_step"] >= 0.80
        km = 125 if i == len(RADII) else RADII[i]
        below = bool(i < len(RADII) and all(km < 0.5 * v for v in VARIO[dm]))
        dec[dm] = {"range_m2": label(i), "range_b1": label(o["range_b1"]), "share_within_one_step": o["block100"]["range_m2_within_one_step"],
                   "reportable": bool(reportable), "below_half_variogram": below, "counts": bool(reportable and below)}
    verdict = "restorable" if sum(d["counts"] for d in dec.values()) >= 3 else "descriptive only"
    res = {"radii": RADII, "domains": out, "decision": {"by_domain": dec, "verdict": verdict, "guard": guard, "guard_all_ok": all(guard.values())}}
    (RESULTS / "paper9_a11_results.json").write_text(json.dumps(res, default=float))
    with open(RESULTS / "paper9_a11_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "radius_km", "auc_m2", "lo100", "hi100", "lo200", "hi200", "auc_b1", "diff_lo100", "diff_hi100", "enr10_m2", "enr_lo100", "enr_hi100", "enr10_b1"])
        for dm, o in out.items():
            for k, r in enumerate(RADII):
                w.writerow([dm, r, o["auc_m2"][k], *o["block100"]["auc_m2"][k], *o["block200"]["auc_m2"][k], o["auc_b1"][k],
                            *o["block100"]["diff"][k], o["enr_m2"][k], *o["block100"]["enr_m2"][k], o["enr_b1"][k]])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
        for a, (dm, o) in zip(ax, out.items()):
            ci = np.array(o["block100"]["auc_m2"])
            a.fill_between(RADII, ci[:, 0], ci[:, 1], alpha=0.2, color="#176b87")
            a.plot(RADII, o["auc_m2"], "o-", color="#176b87", label="model, refitted")
            a.plot(RADII, o["auc_b1"], "s--", color="#c0392b", label="nearest-record distance")
            a.axhline(0.5, color="grey", lw=0.8)
            a.set_title(dm.replace("_", " "))
            a.set_xlabel("records within r km hidden")
        ax[0].set_ylabel("held-out AUC")
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / "paper9_a11_refit_truncation.png", dpi=150)
        fig.savefig(FIGURES / "paper9_a11_refit_truncation.pdf")
    except Exception as e:
        log("figure skipped", e)
    for dm, o in out.items():
        log(dm)
        for k, r in enumerate(RADII):
            log("  r %3d M2 %.3f [%.3f,%.3f] B1 %.3f diff [%+.3f,%+.3f] e10 %.2f [%.2f,%.2f] b1e %.2f" % (
                r, o["auc_m2"][k], *o["block100"]["auc_m2"][k], o["auc_b1"][k], *o["block100"]["diff"][k],
                o["enr_m2"][k], *o["block100"]["enr_m2"][k], o["enr_b1"][k]))
        log("  range", dec[dm], o["block100"]["range_m2_share"], "200km within", round(o["block200"]["range_m2_within_one_step"], 2))
    log("VERDICT", verdict, "guards", all(guard.values()), guard)


if __name__ == "__main__":
    main()
