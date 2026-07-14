"""Sensitivity of NGETF geographic holdouts to the sampled unlabeled negatives."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from paper9_exact_gis_baseline_benchmark import (
    STATES, auc, feature_matrix, predict, read_csv, top_metrics, train_logistic,
)

PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
GRID = PROJECT / "data" / "processed" / "western_us_gold_transfer_grid_full_geology_fault_gravity.csv"
OUT = PROJECT / "results" / "paper9_pu_sampling_sensitivity.csv"


def ranks(values):
    order = np.argsort(values)
    out = np.empty(len(values), dtype=float)
    out[order] = np.arange(len(values), dtype=float)
    return out


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1])


def main():
    rows = read_csv(GRID)
    x, _ = feature_matrix(rows, include_full=True)
    y = np.array([int(row["known_gold_positive"]) for row in rows])
    output = []
    for state_index, state in enumerate(STATES):
        train = np.array([i for i, row in enumerate(rows) if row["state"] != state])
        test = np.array([i for i, row in enumerate(rows) if row["state"] == state])
        pos, unl = train[y[train] == 1], train[y[train] == 0]
        draws = []
        aucs, enrichments = [], []
        for draw in range(25):
            rng = np.random.default_rng(9000 + state_index * 100 + draw)
            neg = rng.choice(unl, size=min(len(pos), len(unl)), replace=False)
            fit = np.concatenate([pos, neg])
            rng.shuffle(fit)
            w = train_logistic(x[fit], y[fit])
            score = predict(w, x[test])
            draws.append(score)
            aucs.append(auc(y[test], score))
            enrichments.append(top_metrics(y[test], score)["enrichment"])
        draws = np.vstack(draws)
        top_sets = []
        for score in draws:
            k = max(1, round(len(test) * 0.10))
            top_sets.append(set(np.argsort(score)[::-1][:k]))
        jaccard = [len(a & b) / len(a | b) for a, b in combinations(top_sets, 2)]
        mean_rank = ranks(draws.mean(axis=0))
        correlations = [corr(ranks(score), mean_rank) for score in draws]
        output.append({
            "test_state": state,
            "negative_draws": 25,
            "auc_median": float(np.median(aucs)),
            "auc_2p5": float(np.quantile(aucs, 0.025)),
            "auc_97p5": float(np.quantile(aucs, 0.975)),
            "top10_enrichment_median": float(np.median(enrichments)),
            "top10_enrichment_2p5": float(np.quantile(enrichments, 0.025)),
            "top10_enrichment_97p5": float(np.quantile(enrichments, 0.975)),
            "mean_pairwise_top10_jaccard": float(np.mean(jaccard)),
            "mean_rank_correlation_to_ensemble": float(np.mean(correlations)),
        })
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(OUT)


if __name__ == "__main__":
    main()
