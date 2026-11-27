# Scale-Aware Uncertainty-Aware Machine Learning for Gold Prospectivity Mapping

This repository reproduces public-data experiments for a study of gold prospectivity mapping in the western United States. It is a research prototype and field-priority aid, not a drilling recommendation system or a statement that gold is present.

## Correction to earlier releases

Releases up to v1.2.1 presented a label-centred context-removal audit: the BC MINFILE spatial-buffer audit, the evidence-range curve and the "target-conditioned evidence-range certificate" (range roughly 27 km). That operation hides records only around gold-labelled cells, which is not a neutral removal, so its curve does not measure how far the evidence reaches. That reading is withdrawn. How much of the decline is artificial is not established. Statements below that rest on it are superseded. The earlier files remain for the record.

## Revised analysis

The scripts in the table below reproduce the revised study and resolve paths from the repository root. Add the raw files listed in `data/SOURCES.md` first. Each analysis script's result files in `results/` share its prefix.

| Script | What it computes |
|---|---|
| `paper9_a1_exclusion_vs_context_removal.py` | Label-centred context removal against dead zones (original setting) |
| `paper9_a1b_matched_removal_control.py` | Random-centred removal control and truncation (original setting) |
| `paper9_a4a8_enrichment_blocks.py` | Block intervals and enrichment; input to later scripts |
| `paper9_a11_refit_truncation.py` | Truncation with refitting |
| `paper9_a14_mask_scaling_joint.py` | Coverage mask, training-only scaling, refit-aware intervals |
| `paper9_a15_geology_model.py` | Geology and geophysics model against the distance baseline |
| `paper9_a16_primary_setting_reruns.py` | Dead zones, training-positive null, effort, stability, robustness |
| `paper9_a17_bc_labelcentred_primary.py` | Label-centred removal against truncation, British Columbia |
| `paper9_a18_border_draws_labelscale.py` | Number of draws, border row, co-location, label radius |
| `paper9_boundaries.py` | Official boundary masks from Natural Earth |
| `paper9_figures.py` | The three figures, drawn from the data and result files; takes an output folder |

## What is included

- Geographic holdout experiments across Nevada, Arizona, California, and Utah.
- Independent transfer from the western United States to Alaska and the Northern Rockies.
- An exact SGMC polygon-containment workflow: each grid-cell center is tested directly against public lithology polygon rings.
- Public mapped-fault density and a clearly labeled trace-junction proxy, plus magnetic and gravity feature workflows.
- Comparisons with weights of evidence, a transparent MaxEnt-style feature-class model, logistic regression, random forest, and XGBoost using the same positive-unlabeled resampling protocol.
- A completed exact-GIS result table and the derived input tables used to reproduce it.
- An external-source USMIN Nevada audit. USMIN is not used to fit NGETF; it is a limited corroboration check using an independent USGS mine/prospect feature inventory.
- An independent British Columbia evaluation using the BC Geological Survey MINFILE catalogue, plus 25 km and 50 km spatial-buffer audits that remove non-gold records close to gold evaluation labels.
- A blind, deposit-model-specific transfer from western-US MRDS porphyry-Au records to independent BC MINFILE records carrying formal L02, L03, or L04 porphyry-Au codes.
- A target-conditioned evidence-range certificate, which quantifies retained discrimination from 0 to 100 km of context exclusion and estimates the local scale at which model evidence remains useful.
- Candidate-screening summaries showing how much of the evaluation grid must be reviewed to recover known gold-positive cells under base and buffered conditions.
- A Nevada epithermal-descriptor audit. It shows why a deposit-model-aligned geology-and-structure bundle should be preferred to generic mineral-context features for this subtype. The audit uses explicit MRDS text descriptors and is clearly presented as a proxy, not as a curated deposit database.

## Reproduction

Each script resolves its inputs from a `PROJECT` constant declared near the top of the file. Set it to the path of your local checkout before running anything below; the committed value points at the machine the analysis was run on.

1. Create an environment with `python -m pip install -r requirements.txt`.
2. Download the public source files listed in `data/SOURCES.md` into `data/raw/`.
3. The two derived grid tables are included in `data/processed/`, allowing the released holdout tables to be inspected directly.
4. Run `python scripts/paper9_exact_gis_baseline_benchmark.py --baselines-from-existing` to reproduce the exact-table geographic benchmark, or run it without the flag after downloading the large SGMC and USGS grid files listed in `data/SOURCES.md`.
5. Run `python scripts/paper9_usmin_external_audit.py` after downloading the USMIN Nevada point archive to reproduce the independent-source audit.
6. Run `python scripts/paper9_second_independent_province.py` for the province-transfer study.
7. Run the BC MINFILE validation script, followed by the BC spatial-buffer-audit, candidate-screening, and evidence-range scripts, to reproduce the independent-catalog and scale-audit analyses.
8. Run `python scripts/paper9_epithermal_geology_bundle_audit.py` to reproduce the public Nevada subtype audit. It requires only the included processed grids and processed public occurrence coordinates.
9. Download the public MRDS flat CSV archive into `data/raw/` as described in `data/SOURCES.md`, then run `python scripts/paper9_bc_minfile_porphyry_blind_audit.py`. The script retrieves the typed MINFILE layer directly from the BC Geological Survey service.

## Important limitations

Known mineral occurrences are presence-only labels; unlabeled cells are not confirmed negatives. The study therefore uses balanced positive-unlabeled resampling and evaluates rankings on geographic holdouts. NGETF is interpretable and competitive, not a universal replacement for weights of evidence, MaxEnt-style models, logistic regression, random forest, or XGBoost: different methods lead in different held-out states. The Nevada epithermal audit is based on 32 positive grid cells constructed from MRDS text descriptors, so it is directional evidence for deposit-model-aware features, not broad subtype validation. The blind BC porphyry-Au transfer tests a 0.50-degree regional screening grid and a 20 km occurrence radius; it validates regional ranking rather than deposits, resources, or drill targets. It supports transferable mineral-context signal, but it does not show that NGETF is better than the simpler single-scale baseline. The BC evidence-range audit estimates a 50% retained-discrimination range of about 27 km after nearby non-gold context is removed. The method is therefore supported as a local exploration-prioritization aid, not as a stand-alone long-range gold detector. The mapped-fault junction measure is a regional public-map proxy, not a substitute for local structural interpretation, permits, drilling, or field verification. USMIN is an external mine/prospect inventory rather than a gold-only discovery label.

## Data and attribution

The project relies on public USGS datasets. Raw data are not redistributed here. See `data/SOURCES.md` for the original sources and terms. The package includes only code, public processed occurrence coordinates, derived grid tables, figures, and result summaries released under the repository license. It excludes manuscript drafts, correspondence, review material, credentials, and private data.

## Citation

See `CITATION.cff`. Please cite the manuscript and original USGS data sources when using this work.
