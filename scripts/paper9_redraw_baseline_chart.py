"""Redraw the exact-GIS baseline figure after adding the MaxEnt-style model."""

import importlib.util
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "paper9_exact_gis_baseline_benchmark.py"
spec = importlib.util.spec_from_file_location("paper9_exact", SCRIPT)
paper9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper9)

rows = paper9.read_csv(PROJECT / "results" / "paper9_established_baseline_comparison.csv")
paper9.draw_baseline_chart(rows, PROJECT / "figures" / "paper9_established_baseline_comparison.pdf")
