"""A1: context-removal evidence-range curve versus a training-exclusion (dead-zone) buffer.

Pre-specification: results/paper9_a1_PRESPEC.md (written before any run).
Existing scripts, results and manuscripts are not modified; this file only imports from them.

Operations at radius r (km):
  (i)  CONTEXT-REMOVAL: non-gold context records within r km of the test-domain gold
       labels are removed before the test cells' context-distance features are built.
  (ii) TRAINING-EXCLUSION: training cells whose centers lie within r km of any test-domain
       cell center are dropped from model fitting (variant ii_gold: within r km of a test
       gold label instead).
Domains: four leave-one-state-out folds (model M2, NGETF transfer field) and the British
Columbia MINFILE test (NGETF mode, trained on the western US 0.5-degree grid).
"""

import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paper9_bc_minfile_external_validation import (  # noqa: E402
    BC, auc as bc_auc, feature_map, haversine, make_grid, read_bc_minfile,
    read_western_mrds, run_model, top_enrichment,
)
from paper9_bc_minfile_buffer_audit import remove_near_gold  # noqa: E402
from paper9_exact_gis_baseline_benchmark import (  # noqa: E402
    STATES, auc as g_auc, predict, top_metrics, train_logistic,
)
from paper9_exploration_bias_control import build as build_features  # noqa: E402

PROJECT = HERE.parent
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
GRID_CSV = PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
MRDS_ZIP = PROJECT / "data" / "raw" / "mrds_flat_csv.zip"

RADII = [0, 5, 10, 25, 50, 75, 100]
BOOT = 1000
LOSO_SEEDS = [818, 819, 820]
BC_SEED_OFFSETS = [20260900, 20270900, 20280900]

STATE_BOX = {
    "Nevada": {"lat": (35.0, 42.0), "lon": (-120.2, -114.0)},
    "Arizona": {"lat": (31.2, 37.1), "lon": (-115.2, -109.0)},
    "California": {"lat": (32.5, 42.1), "lon": (-124.6, -114.0)},
    "Utah": {"lat": (36.9, 42.1), "lon": (-114.1, -109.0)},
}
CRITICAL_GROUPS = {
    "copper": ["copper", "cu"], "lithium": ["lithium", "li"], "nickel": ["nickel", "ni"],
    "cobalt": ["cobalt", "co"],
    "rare_earth": ["rare earth", "ree", "yttrium", "lanthanum", "cerium", "neodymium"],
    "uranium": ["uranium", "u"], "manganese": ["manganese", "mn"], "tungsten": ["tungsten", "w"],
    "molybdenum": ["molybdenum", "mo"],
}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- LOSO data ----
def parse_float(value, default=None):
    try:
        text = str(value).strip().replace("<", "").replace(">", "").replace("=", "")
        return float(text) if text else default
    except ValueError:
        return default


def state_for(lat, lon):
    for state, box in STATE_BOX.items():
        if box["lat"][0] <= lat <= box["lat"][1] and box["lon"][0] <= lon <= box["lon"][1]:
            return state
    return None


def is_gold(text):
    return bool(re.search(r"\bgold\b|\bau\b", f" {text.lower()} "))


def group_for(text):
    low = f" {text.lower()} "
    return [g for g, keys in CRITICAL_GROUPS.items()
            if any(re.search(rf"\b{re.escape(k)}\b", low) for k in keys)]


def read_mrds_by_state():
    gold = {s: [] for s in STATE_BOX}
    context = {s: {g: [] for g in CRITICAL_GROUPS} for s in STATE_BOX}
    context_all = {s: [] for s in STATE_BOX}
    with zipfile.ZipFile(MRDS_ZIP) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt", ".tsv"))]
        sizes = {i.filename: i.file_size for i in zf.infolist()}
        member = sorted(members, key=lambda n: sizes.get(n, 0), reverse=True)[0]
        sample = zf.open(member).read(8192).decode("utf-8", errors="replace")
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        reader = csv.DictReader((l.decode("utf-8", errors="replace") for l in zf.open(member)), delimiter=delim)
        low = {f.lower(): f for f in (reader.fieldnames or []) if f}
        lat_f = next(low[x] for x in ["latitude", "lat", "y"] if x in low)
        lon_f = next(low[x] for x in ["longitude", "lon", "long", "x"] if x in low)
        for row in reader:
            lat, lon = parse_float(row.get(lat_f)), parse_float(row.get(lon_f))
            if lat is None or lon is None:
                continue
            state = state_for(lat, lon)
            if state is None:
                continue
            text = " ".join(str(v) for v in row.values() if v is not None)
            if is_gold(text):
                gold[state].append((lat, lon))
                continue
            for g in group_for(text):
                context[state][g].append((lat, lon))
                context_all[state].append((lat, lon))
    return gold, context, context_all


def nearest_many(glat, glon, points, chunk=4000):
    if not points:
        return np.full(len(glat), 9999.0)
    pts = np.asarray(points, dtype=float)
    plat, plon = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    gl, go = np.radians(np.asarray(glat, dtype=float)), np.radians(np.asarray(glon, dtype=float))
    best = np.full(len(gl), 9999.0)
    for s in range(0, len(pts), chunk):
        e = min(s + chunk, len(pts))
        h = np.sin((plat[s:e][None, :] - gl[:, None]) / 2) ** 2
        h += np.cos(gl)[:, None] * np.cos(plat[s:e])[None, :] * np.sin((plon[s:e][None, :] - go[:, None]) / 2) ** 2
        best = np.minimum(best, (6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(h, 1.0)))).min(axis=1))
    return best


def remove_near(points, gold_points, r):
    if r <= 0 or not points:
        return list(points)
    p = np.asarray(points, dtype=float)
    d = nearest_many(p[:, 0], p[:, 1], gold_points)
    return [pt for pt, dist in zip(points, d) if dist > r]


def context_columns(rows, state, context, context_all, gold_points, r):
    """Recompute the held-out state's distance_to_nongold_* columns after removing records near its gold labels."""
    idx = [i for i, row in enumerate(rows) if row["state"] == state]
    lat = np.array([float(rows[i]["latitude"]) for i in idx])
    lon = np.array([float(rows[i]["longitude"]) for i in idx])
    cols = {"distance_to_nongold_all_critical_km": nearest_many(lat, lon, remove_near(context_all[state], gold_points, r))}
    for g in CRITICAL_GROUPS:
        cols[f"distance_to_nongold_{g}_km"] = nearest_many(lat, lon, remove_near(context[state][g], gold_points, r))
    return idx, cols


def fit_pu_masked(rows, x, train_states, seed, allowed=None):
    """Same procedure as paper9_exploration_bias_control.fit_pu_local; `allowed` optionally drops training cells."""
    rng = np.random.default_rng(seed)
    y = np.array([int(r["known_gold_positive"]) for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["state"] in train_states])
    if allowed is not None:
        train = train[allowed[train]]
    pos, unl = train[y[train] == 1], train[y[train] == 0]
    preds = []
    for _ in range(10):
        neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
        fit = np.concatenate([pos, neg])
        rng.shuffle(fit)
        preds.append(predict(train_logistic(x[fit], y[fit]), x))
    return np.vstack(preds).mean(axis=0), int(len(train)), int(y[train].sum())


# ---------------------------------------------------------------- metrics ----
def boot_ci(y, s, auc_fn, enr_fn, seed):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    a, e = [], []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        a.append(auc_fn(y[i], s[i]))
        e.append(enr_fn(y[i], s[i]))
    qa, qe = np.quantile(a, [0.025, 0.975]), np.quantile(e, [0.025, 0.975])
    return [float(qa[0]), float(qa[1])], [float(qe[0]), float(qe[1])]


def loso_enr(y, s):
    return top_metrics(y, s)["enrichment"]


def bc_enr(y, s):
    return top_enrichment(y, s)[0]


# ---------------------------------------------------------------- main ----
def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    out = []

    # ---------------- LOSO ----------------
    rows = list(csv.DictReader(open(GRID_CSV, encoding="utf-8")))
    labels = np.array([int(r["known_gold_positive"]) for r in rows])
    gold, context, context_all = read_mrds_by_state()
    log("MRDS gold points by state:", {s: len(v) for s, v in gold.items()})

    # guard 1: recomputed r=0 features equal stored columns
    maxdiff = 0.0
    for state in STATES:
        idx, cols = context_columns(rows, state, context, context_all, gold[state], 0)
        for col, val in cols.items():
            stored = np.array([float(rows[i][col]) for i in idx])
            maxdiff = max(maxdiff, float(np.abs(stored - val).max()))
    log(f"GUARD LOSO feature reproduction: max |stored - recomputed| = {maxdiff:.5f} km (tolerance 0.0015)")
    guard = {"loso_feature_max_abs_diff_km": maxdiff, "loso_feature_ok": maxdiff <= 0.0015}
    if not guard["loso_feature_ok"]:
        (RESULTS / "paper9_a1_guard.json").write_text(json.dumps(guard, indent=2))
        raise SystemExit("GUARD FAILED: LOSO features not reproduced")

    existing = {}
    for r in csv.DictReader(open(RESULTS / "paper9_exploration_bias_control.csv", encoding="utf-8")):
        if r["model"] == "M2_ngetf":
            existing[r["test_state"]] = (float(r["auc"]), float(r["top10_enrichment"]))

    coords = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    states_arr = np.array([r["state"] for r in rows])

    for si, state in enumerate(STATES):
        test_idx = np.where(states_arr == state)[0]
        y_test = labels[test_idx]
        train_states = [s for s in STATES if s != state]
        train_mask_states = np.isin(states_arr, train_states)
        # nearest test cell center, and nearest test gold label, for each training row
        d_cell = np.full(len(rows), np.inf)
        d_gold = np.full(len(rows), np.inf)
        tr = np.where(train_mask_states)[0]
        d_cell[tr] = nearest_many(coords[tr, 0], coords[tr, 1], [tuple(c) for c in coords[test_idx]])
        d_gold[tr] = nearest_many(coords[tr, 0], coords[tr, 1], gold[state])
        for r in RADII:
            variants = {}
            # (i) context-removal
            rows_i = [dict(x) for x in rows]
            idx, cols = context_columns(rows, state, context, context_all, gold[state], r)
            for col, val in cols.items():
                for i, v in zip(idx, val):
                    rows_i[i][col] = float(v)
            xi, _ = build_features(rows_i, "M2_ngetf")
            x0, _ = build_features(rows, "M2_ngetf")
            for name, xmat, allowed in [
                ("context_removal", xi, None),
                ("train_excl_cells", x0, None if r == 0 else ~(d_cell <= r)),
                ("train_excl_gold", x0, None if r == 0 else ~(d_gold <= r)),
            ]:
                scores, nfit, npos_fit = [], 0, 0
                seed_auc = []
                for seed in LOSO_SEEDS:
                    sc, nfit, npos_fit = fit_pu_masked(rows, xmat, train_states, seed, allowed)
                    scores.append(sc[test_idx])
                    seed_auc.append(g_auc(y_test, sc[test_idx]))
                mean_sc = np.mean(scores, axis=0)
                a = g_auc(y_test, mean_sc)
                e = loso_enr(y_test, mean_sc)
                ci_a, ci_e = boot_ci(y_test, mean_sc, g_auc, loso_enr, seed=7000 + 100 * si + r)
                single = {"auc": seed_auc[0], "enr": loso_enr(y_test, scores[0])}
                out.append({
                    "domain": state, "operation": name, "radius_km": r,
                    "test_cells": int(len(test_idx)), "test_positive_cells": int(y_test.sum()),
                    "train_cells_used": nfit, "train_positive_cells_used": npos_fit,
                    "auc": a, "auc_ci_low": ci_a[0], "auc_ci_high": ci_a[1],
                    "top10_enrichment": e, "enr_ci_low": ci_e[0], "enr_ci_high": ci_e[1],
                    "seed_auc_min": float(min(seed_auc)), "seed_auc_max": float(max(seed_auc)),
                    "seed818_auc": single["auc"], "seed818_enrichment": single["enr"],
                })
                if r == 0 and name == "context_removal":
                    ea, ee = existing[state]
                    guard[f"loso_{state}_auc_seed818"] = single["auc"]
                    guard[f"loso_{state}_auc_existing"] = ea
                    guard[f"loso_{state}_enr_seed818"] = single["enr"]
                    guard[f"loso_{state}_enr_existing"] = ee
                    ok = abs(single["auc"] - ea) <= 0.005 and abs(single["enr"] - ee) <= 0.05
                    guard[f"loso_{state}_ok"] = bool(ok)
                    log(f"GUARD {state} r=0 seed 818: AUC {single['auc']:.4f} vs existing {ea:.4f}; enr {single['enr']:.3f} vs {ee:.3f} -> {'OK' if ok else 'FAILED'}")
                log(f"{state:10s} r={r:3d} {name:16s} AUC {a:.4f} [{ci_a[0]:.3f},{ci_a[1]:.3f}] enr {e:.2f} train_cells {nfit} pos {npos_fit}")
        if not all(guard.get(f"loso_{s}_ok", True) for s in STATES[: si + 1]):
            (RESULTS / "paper9_a1_guard.json").write_text(json.dumps(guard, indent=2))
            raise SystemExit("GUARD FAILED for LOSO baseline; stopping")

    # ---------------- BC ----------------
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", {"lat": (31.0, 42.5), "lon": (-124.8, -109.0)}, west_gold, west_context)
    bc_rows_base = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
    wl = np.array([[r["latitude"], r["longitude"]] for r in west_rows])
    bl = np.array([[r["latitude"], r["longitude"]] for r in bc_rows_base])
    d_cell_w = haversine(wl[:, 0], wl[:, 1], [tuple(c) for c in bl])
    d_gold_w = haversine(wl[:, 0], wl[:, 1], bc_gold)
    log(f"BC: west cells {len(west_rows)}, BC cells {len(bc_rows_base)}; nearest BC cell to a western training cell: "
        f"min {d_cell_w.min():.0f} km; nearest BC gold label: min {d_gold_w.min():.0f} km")
    for r in RADII:
        if r == 0:
            ctx = bc_context
        else:
            ctx, _ = remove_near_gold(bc_context, bc_gold, float(r))
        for name in ("context_removal", "train_excl_cells", "train_excl_gold"):
            rows_use = west_rows + make_grid("British_Columbia_MINFILE", BC, bc_gold, ctx if name == "context_removal" else bc_context)
            x, _ = feature_map(rows_use, west_rows)
            y = np.array([int(row["known_gold_positive"]) for row in rows_use])
            test_idx = np.arange(len(west_rows), len(rows_use))
            train_all = np.arange(len(west_rows))
            if name == "train_excl_cells" and r > 0:
                train_idx = train_all[~(d_cell_w <= r)]
            elif name == "train_excl_gold" and r > 0:
                train_idx = train_all[~(d_gold_w <= r)]
            else:
                train_idx = train_all
            scores, seed_auc = [], []
            for off in BC_SEED_OFFSETS:
                sc = run_model(x, y, train_idx, test_idx, "ngetf", seed=off + int(r))
                scores.append(sc)
                seed_auc.append(bc_auc(y[test_idx], sc))
            mean_sc = np.mean(scores, axis=0)
            yt = y[test_idx]
            a, e = bc_auc(yt, mean_sc), bc_enr(yt, mean_sc)
            ci_a, ci_e = boot_ci(yt, mean_sc, bc_auc, bc_enr, seed=9000 + r)
            out.append({
                "domain": "British_Columbia", "operation": name, "radius_km": r,
                "test_cells": int(len(test_idx)), "test_positive_cells": int(yt.sum()),
                "train_cells_used": int(len(train_idx)), "train_positive_cells_used": int(y[train_idx].sum()),
                "auc": a, "auc_ci_low": ci_a[0], "auc_ci_high": ci_a[1],
                "top10_enrichment": e, "enr_ci_low": ci_e[0], "enr_ci_high": ci_e[1],
                "seed_auc_min": float(min(seed_auc)), "seed_auc_max": float(max(seed_auc)),
                "seed818_auc": seed_auc[0], "seed818_enrichment": bc_enr(yt, scores[0]),
            })
            if name == "context_removal" and r in (0, 25, 50):
                ex = {0: (0.9584513, 4.1993), 25: (0.7389702, 1.1032), 50: (0.6170413, 0.3203)}[r]
                ok = abs(seed_auc[0] - ex[0]) <= 0.005 and abs(bc_enr(yt, scores[0]) - ex[1]) <= 0.05
                guard[f"bc_r{r}_auc_seed_existing"] = seed_auc[0]
                guard[f"bc_r{r}_auc_existing"] = ex[0]
                guard[f"bc_r{r}_enr_seed_existing"] = bc_enr(yt, scores[0])
                guard[f"bc_r{r}_enr_existing"] = ex[1]
                guard[f"bc_r{r}_ok"] = bool(ok)
                log(f"GUARD BC r={r}: AUC {seed_auc[0]:.4f} vs {ex[0]:.4f}; enr {bc_enr(yt, scores[0]):.3f} vs {ex[1]:.3f} -> {'OK' if ok else 'FAILED'}")
            log(f"BC r={r:3d} {name:16s} AUC {a:.4f} [{ci_a[0]:.3f},{ci_a[1]:.3f}] enr {e:.2f} train_cells {len(train_idx)}")

    guard["all_ok"] = all(v for k, v in guard.items() if k.endswith("_ok"))
    (RESULTS / "paper9_a1_guard.json").write_text(json.dumps(guard, indent=2), encoding="utf-8")
    with (RESULTS / "paper9_a1_exclusion_vs_context_removal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    (RESULTS / "paper9_a1_exclusion_vs_context_removal.json").write_text(
        json.dumps({"radii_km": RADII, "bootstrap_replicates": BOOT, "guard": guard, "results": out}, indent=2), encoding="utf-8")
    log("wrote results; guard all_ok =", guard["all_ok"])

    # ---------------- decision rule ----------------
    domains = STATES + ["British_Columbia"]
    index = {(r["domain"], r["operation"], r["radius_km"]): r for r in out}
    adds, max_diff = [], {}
    for d in domains:
        flag, mdiff = False, 0.0
        for r in RADII:
            ci_, ii = index[(d, "context_removal", r)], index[(d, "train_excl_cells", r)]
            mdiff = max(mdiff, abs(ci_["auc"] - ii["auc"]))
            if r >= 25 and (ii["auc"] - ci_["auc"]) >= 0.05 and ci_["auc_ci_high"] < ii["auc_ci_low"]:
                flag = True
        adds.append(flag)
        max_diff[d] = mdiff
    n_add = int(sum(adds))
    if n_add >= 3:
        verdict = "context-removal adds information"
    elif all(v < 0.02 for v in max_diff.values()):
        verdict = "equivalent"
    else:
        verdict = "partly different"
    decision = {"rule_domains_meeting_adds_information": dict(zip(domains, adds)), "n_domains": n_add,
                "max_abs_auc_difference_by_domain": max_diff, "verdict": verdict}
    (RESULTS / "paper9_a1_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log("DECISION:", json.dumps(decision))

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
    style = {"context_removal": ("#176b87", "o", "Context-removal (existing audit)"),
             "train_excl_cells": ("#c0392b", "s", "Training-exclusion around test cells"),
             "train_excl_gold": ("#e08e0b", "^", "Training-exclusion around test gold labels")}
    for ax, d in zip(axes, domains):
        for name, (col, mk, lab) in style.items():
            rr = [index[(d, name, r)] for r in RADII]
            ax.plot(RADII, [x["auc"] for x in rr], color=col, marker=mk, label=lab, ls="-" if name != "train_excl_gold" else "--")
            if name != "train_excl_gold":
                ax.fill_between(RADII, [x["auc_ci_low"] for x in rr], [x["auc_ci_high"] for x in rr], color=col, alpha=0.15)
        ax.axhline(0.5, color="#777", ls=":", lw=1)
        ax.set_title(d.replace("_", " "))
        ax.set_xlabel("radius r (km)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("held-out AUC")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "paper9_a1_exclusion_vs_context_removal.pdf")
    fig.savefig(FIGURES / "paper9_a1_exclusion_vs_context_removal.png", dpi=170)
    log("figure written")


if __name__ == "__main__":
    main()
