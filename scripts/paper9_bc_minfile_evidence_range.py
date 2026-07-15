"""Target-conditioned evidence-range curve for BC MINFILE validation.

This diagnostic reports how discrimination changes when non-gold context
records near known gold evaluation labels are removed.  It is a validation
audit, not a deployment feature: evaluation labels are used only to measure
the spatial range over which the model's evidence remains informative.
"""

import csv
import json
from pathlib import Path

import numpy as np

from paper9_bc_minfile_external_validation import (
    BC,
    RESULTS,
    WEST,
    auc,
    bootstrap_auc,
    feature_map,
    make_grid,
    read_bc_minfile,
    read_western_mrds,
    run_model,
    top_enrichment,
)
from paper9_bc_minfile_buffer_audit import remove_near_gold


BUFFERS = [0.0, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    west_gold, west_context = read_western_mrds()
    bc_gold, bc_context, _ = read_bc_minfile()
    west_rows = make_grid("Western_US_MRDS", WEST, west_gold, west_context)
    output = []

    for buffer_km in BUFFERS:
        if buffer_km == 0:
            context = bc_context
            remaining = len(context["all_nongold"])
        else:
            context, summary = remove_near_gold(bc_context, bc_gold, buffer_km)
            remaining = summary["all_nongold"]["after"]
        rows = west_rows + make_grid("British_Columbia_MINFILE", BC, bc_gold, context)
        x, _ = feature_map(rows, west_rows)
        y = np.array([int(row["known_gold_positive"]) for row in rows])
        train = np.arange(len(west_rows))
        test = np.arange(len(west_rows), len(rows))
        score = run_model(x, y, train, test, "ngetf", seed=20260900 + int(buffer_km))
        labels = y[test]
        enrichment, hits, top_cells = top_enrichment(labels, score)
        ci = bootstrap_auc(labels, score, seed=20261000 + int(buffer_km))
        output.append({
            "context_exclusion_buffer_km": buffer_km,
            "test_cells": int(len(labels)),
            "test_positive_cells": int(labels.sum()),
            "all_nongold_context_records_remaining": int(remaining),
            "auc": auc(labels, score),
            "auc_ci_95_low": ci[0],
            "auc_ci_95_high": ci[1],
            "top10_cells": top_cells,
            "top10_gold_positive_cells": hits,
            "top10_enrichment": enrichment,
        })

    base = output[0]["auc"]
    for row in output:
        row["retained_discrimination"] = (
            (row["auc"] - 0.5) / (base - 0.5) if base > 0.5 else float("nan")
        )

    path = RESULTS / "paper9_bc_minfile_evidence_range_curve.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    half_range = None
    for left, right in zip(output, output[1:]):
        if left["retained_discrimination"] >= 0.5 >= right["retained_discrimination"]:
            slope = (
                right["retained_discrimination"] - left["retained_discrimination"]
            ) / (right["context_exclusion_buffer_km"] - left["context_exclusion_buffer_km"])
            half_range = left["context_exclusion_buffer_km"] + (
                0.5 - left["retained_discrimination"]
            ) / slope
            break

    metadata = {
        "definition": (
            "Retained discrimination D(b) = (AUC(b)-0.5)/(AUC(0)-0.5), where "
            "b is the exclusion distance applied to non-gold context around "
            "known gold evaluation labels."
        ),
        "interpretation": (
            "This is an audit-only estimate of evidence locality, not a "
            "parameter available when forecasting unknown targets."
        ),
        "half_retained_discrimination_range_km": half_range,
        "results": output,
    }
    (RESULTS / "paper9_bc_minfile_evidence_range_curve.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        buffers = [row["context_exclusion_buffer_km"] for row in output]
        retained = [row["retained_discrimination"] for row in output]
        aucs = [row["auc"] for row in output]
        axes[0].plot(buffers, aucs, marker="o", color="#176b87")
        axes[0].axhline(0.5, color="#777777", linestyle="--", linewidth=1)
        axes[0].set(xlabel="Context-exclusion buffer (km)", ylabel="AUC",
                    title="External discrimination under stricter buffers")
        axes[0].grid(alpha=0.25)
        axes[1].plot(buffers, retained, marker="o", color="#a43d18")
        axes[1].axhline(0.5, color="#777777", linestyle="--", linewidth=1)
        if half_range is not None:
            axes[1].axvline(half_range, color="#777777", linestyle=":", linewidth=1)
            axes[1].annotate(f"50% range: {half_range:.1f} km",
                             (half_range, 0.5), xytext=(5, 8),
                             textcoords="offset points")
        axes[1].set(xlabel="Context-exclusion buffer (km)",
                    ylabel="Retained discrimination",
                    title="Evidence-range certificate")
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            Path(__file__).resolve().parents[1] / "figures"
            / "paper9_bc_minfile_evidence_range_curve.pdf",
            bbox_inches="tight",
        )
        plt.close(fig)
    except ImportError:
        pass

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
