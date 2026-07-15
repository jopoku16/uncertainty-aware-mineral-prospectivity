"""Candidate-screening analysis for the independent BC validation.

Reports how much of a grid would need follow-up to recover 50% or 80% of
known gold-positive cells.  These are screening-efficiency quantities, not
claims about economic reserves or drilling cost.
"""

import csv
import numpy as np

from paper9_bc_minfile_external_validation import (
    BC,
    RESULTS,
    WEST,
    feature_map,
    make_grid,
    read_bc_minfile,
    read_western_mrds,
    run_model,
)
from paper9_bc_minfile_buffer_audit import remove_near_gold


def candidate_metrics(y, score, context_label):
    order = np.argsort(score)[::-1]
    total_positive = int(y.sum())
    rows = []
    for fraction in (0.05, 0.10, 0.20):
        k = max(1, int(round(len(y) * fraction)))
        hits = int(y[order[:k]].sum())
        rows.append({
            "context_condition": context_label,
            "follow_up_fraction": fraction,
            "follow_up_cells": k,
            "known_gold_cells_found": hits,
            "known_gold_recall": hits / total_positive,
            "positive_rate_in_follow_up_cells": hits / k,
            "enrichment_over_uniform": (hits / k) / (total_positive / len(y)),
        })
    cumulative = np.cumsum(y[order])
    for recall_target in (0.50, 0.80):
        k = int(np.searchsorted(cumulative, int(np.ceil(recall_target * total_positive)), side="left") + 1)
        rows.append({
            "context_condition": context_label,
            "follow_up_fraction": k / len(y),
            "follow_up_cells": k,
            "known_gold_cells_found": int(cumulative[k - 1]),
            "known_gold_recall": cumulative[k - 1] / total_positive,
            "positive_rate_in_follow_up_cells": cumulative[k - 1] / k,
            "enrichment_over_uniform": (cumulative[k - 1] / k) / (total_positive / len(y)),
            "recall_target": recall_target,
        })
    return rows


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", WEST, west_gold, west_context)
    output = []

    for buffer in (None, 25.0, 50.0):
        if buffer is None:
            context, label = bc_context, "Base: gold labels excluded"
        else:
            context, _ = remove_near_gold(bc_context, bc_gold, buffer)
            label = f"{int(buffer)} km: gold labels and nearby non-gold context excluded"
        bc_rows = make_grid("British_Columbia_MINFILE", BC, bc_gold, context)
        rows = west_rows + bc_rows
        x, _ = feature_map(rows, west_rows)
        y = np.array([int(row["known_gold_positive"]) for row in rows])
        train_idx = np.arange(len(west_rows))
        test_idx = np.arange(len(west_rows), len(rows))
        score = run_model(x, y, train_idx, test_idx, "ngetf", seed=20260713 + int(buffer or 0))
        output.extend(candidate_metrics(y[test_idx], score, label))

    path = RESULTS / "paper9_bc_minfile_candidate_screening.csv"
    columns = [
        "context_condition", "recall_target", "follow_up_fraction",
        "follow_up_cells", "known_gold_cells_found", "known_gold_recall",
        "positive_rate_in_follow_up_cells", "enrichment_over_uniform",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)
    print(path)


if __name__ == "__main__":
    main()
