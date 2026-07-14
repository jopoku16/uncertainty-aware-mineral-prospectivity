# Uncertainty-Aware Machine Learning for Mineral Prospectivity Mapping

This repository reproduces public-data experiments for a study of gold prospectivity mapping in the western United States. It is a research prototype and field-priority aid, not a drilling recommendation system or a statement that gold is present.

## What is included

- Geographic holdout experiments across Nevada, Arizona, California, and Utah.
- Independent transfer from the western United States to Alaska and the Northern Rockies.
- An exact SGMC polygon-containment workflow: each grid-cell center is tested directly against public lithology polygon rings.
- Public mapped-fault density and a clearly labeled trace-junction proxy, plus magnetic and gravity feature workflows.
- Comparisons with weights of evidence, logistic regression, random forest, and XGBoost using the same positive-unlabeled resampling protocol.
- A completed exact-GIS result table and the derived input tables used to reproduce it.
- An external-source USMIN Nevada audit. USMIN is not used to fit NGETF; it is a limited corroboration check using an independent USGS mine/prospect feature inventory.

## Reproduction

1. Create an environment with `python -m pip install -r requirements.txt`.
2. Download the public source files listed in `data/SOURCES.md` into `data/raw/`.
3. The two derived grid tables are included in `data/processed/`, allowing the released holdout tables to be inspected directly.
4. Run `python scripts/paper9_exact_gis_baseline_benchmark.py --baselines-from-existing` to reproduce the exact-table geographic benchmark, or run it without the flag after downloading the large SGMC and USGS grid files listed in `data/SOURCES.md`.
5. Run `python scripts/paper9_usmin_external_audit.py` after downloading the USMIN Nevada point archive to reproduce the independent-source audit.
6. Run `python scripts/paper9_second_independent_province.py` for the province-transfer study.

## Important limitations

Known mineral occurrences are presence-only labels; unlabeled cells are not confirmed negatives. The study therefore uses balanced positive-unlabeled resampling and evaluates rankings on geographic holdouts. NGETF is interpretable and competitive, not a universal replacement for weights of evidence, logistic regression, random forest, or XGBoost: different methods lead in different held-out states. The mapped-fault junction measure is a regional public-map proxy, not a substitute for local structural interpretation, permits, drilling, or field verification. USMIN is an external mine/prospect inventory rather than a gold-only discovery label.

## Data and attribution

The project relies on public USGS datasets. Raw data are not redistributed here. See `data/SOURCES.md` for the original sources and terms. The package includes only code, derived grid tables, figures, and result summaries released under the repository license.

## Citation

See `CITATION.cff`. Please cite the manuscript and original USGS data sources when using this work.
