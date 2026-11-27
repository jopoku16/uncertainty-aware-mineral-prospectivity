"""A17 (post hoc): British Columbia, primary setting, model held fixed.
Label-centred removal of context records (records within r km of any BC gold record) against symmetric hiding
(records within r km of each cell), on the same covered cells. Also the share of records removed."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper9_a1b_matched_removal_control as b
import paper9_boundaries as BND
from paper9_a1_exclusion_vs_context_removal import RESULTS, BC_SEED_OFFSETS
from paper9_bc_minfile_external_validation import BC, make_grid, read_bc_minfile, haversine
west_gold, west_context = b.read_western_mrds()
bc_gold, bc_context, _ = read_bc_minfile()
west = make_grid("Western_US_MRDS", b.WEST, west_gold, west_context)
bc = make_grid("British_Columbia_MINFILE", BC, bc_gold, bc_context)
wl = np.array([[r["latitude"], r["longitude"]] for r in west]); bl = np.array([[r["latitude"], r["longitude"]] for r in bc])
yw = np.array([int(r["known_gold_positive"]) for r in west]); yb = np.array([int(r["known_gold_positive"]) for r in bc])
tr = np.where(BND.us_land(wl[:, 0], wl[:, 1]))[0]; te = np.where(BND.bc_province(bl[:, 0], bl[:, 1]))[0]
wd = {g: np.array([r[f"distance_to_{g}_km"] for r in west]) for g in b.BC_GROUPS}
bd = {g: np.array([r[f"distance_to_{g}_km"] for r in bc]) for g in b.BC_GROUPS}
rw = b.bc_raw(wd); mu, sd = rw[tr].mean(0), rw[tr].std(0); sd[sd == 0] = 1.0
ms = [m for off in BC_SEED_OFFSETS for m in b.fit_models_bc((rw - mu) / sd, yw, tr, off)]
score = lambda d: np.mean([m.predict_proba(((b.bc_raw(d) - mu) / sd)[te])[:, 1] for m in ms], axis=0)
Db = {g: b.dist_matrix(bl[:, 0], bl[:, 1], bc_context[g]) for g in b.BC_GROUPS}
rec_gold = {g: (haversine(np.array([p[0] for p in bc_context[g]]), np.array([p[1] for p in bc_context[g]]), bc_gold) if bc_context[g] else np.zeros(0)) for g in b.BC_GROUPS}
out = {"n": int(len(te)), "pos": int(yb[te].sum()), "auc_r0": b.fast_auc(yb[te], score(bd))}
for r in (5, 10, 25, 50):
    keep = {g: rec_gold[g] > r for g in b.BC_GROUPS}
    lab = {g: b.min_over(Db[g], keep[g]) for g in b.BC_GROUPS}
    sym = {g: b.trunc_min(Db[g], r) for g in b.BC_GROUPS}
    out[str(r)] = {"label_centred_auc": b.fast_auc(yb[te], score(lab)), "symmetric_auc": b.fast_auc(yb[te], score(sym)),
                   "label_centred_baseline_auc": b.fast_auc(yb[te], -lab["all_nongold"][te]), "symmetric_baseline_auc": b.fast_auc(yb[te], -sym["all_nongold"][te]),
                   "share_records_removed_label_centred": float(1 - keep["all_nongold"].mean())}
    print(r, out[str(r)], flush=True)
(RESULTS / "paper9_a17_results.json").write_text(json.dumps(out, indent=1, default=float))
print(out["n"], out["pos"], out["auc_r0"])
