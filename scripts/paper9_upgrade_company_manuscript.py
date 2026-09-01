import csv
import json
import subprocess
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.pdfgen import canvas


PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
MANUSCRIPT = PROJECT / "manuscript"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_company_comparison_pdf():
    rows = read_csv(RESULTS / "paper9_company_model_comparison.csv")
    for r in rows:
        for key in ["full_auc", "quadrant_auc", "degree_block_auc", "top10_enrichment"]:
            r[key] = float(r[key])
    out = FIGURES / "paper9_company_model_comparison.pdf"
    c = canvas.Canvas(str(out), pagesize=landscape(letter))
    w, h = landscape(letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 45, "Company-Grade Model Comparison")
    c.setFont("Helvetica", 10)
    c.drawCentredString(w / 2, h - 68, "AUC values use spatial holdout. Enrichment is the known-positive rate in the top 10 percent divided by the map-wide rate.")

    label_x, bar_x = 80, 275
    bar_w = 330
    y = h - 130
    row_gap = 125
    max_enr = max(r["top10_enrichment"] for r in rows)

    for row in rows:
        name = row["model"].replace("_", " ")
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(label_x, y + 38, name)

        metrics = [
            ("Quadrant AUC", row["quadrant_auc"], 1.0, "#2166ac"),
            ("Degree-block AUC", row["degree_block_auc"], 1.0, "#4393c3"),
            ("Top-10 enrichment", row["top10_enrichment"], max_enr, "#b2182b"),
        ]
        for j, (label, value, scale, color) in enumerate(metrics):
            yy = y + 8 - j * 25
            c.setFillColor(colors.black)
            c.setFont("Helvetica", 10)
            c.drawRightString(bar_x - 10, yy + 3, label)
            c.setFillColor(colors.HexColor("#eeeeee"))
            c.rect(bar_x, yy, bar_w, 12, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(color))
            c.rect(bar_x, yy, bar_w * (value / scale), 12, fill=1, stroke=0)
            c.setFillColor(colors.black)
            c.drawString(bar_x + bar_w + 12, yy + 2, f"{value:.3f}" if "AUC" in label else f"{value:.2f}x")
        y -= row_gap
    c.showPage()
    c.save()


def make_company_map_pdf():
    rows = read_csv(RESULTS / "paper9_company_grade_gold_forecast.csv")
    for r in rows:
        r["latitude"] = float(r["latitude"])
        r["longitude"] = float(r["longitude"])
        r["company_probability"] = float(r["company_probability"])
        r["field_confidence"] = float(r["field_confidence"])
    out = FIGURES / "paper9_company_grade_gold_forecast_map.pdf"
    c = canvas.Canvas(str(out), pagesize=letter)
    w, h = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(w / 2, h - 38, "Company-Grade Gold Prospectivity Forecast")
    pad = 60
    plot_w, plot_h = w - 2 * pad, h - 135
    min_lat, max_lat = min(r["latitude"] for r in rows), max(r["latitude"] for r in rows)
    min_lon, max_lon = min(r["longitude"] for r in rows), max(r["longitude"] for r in rows)

    def sx(lon):
        return pad + (lon - min_lon) / (max_lon - min_lon) * plot_w

    def sy(lat):
        return 85 + (lat - min_lat) / (max_lat - min_lat) * plot_h

    zone_colors = {
        "drill_ready_review": colors.HexColor("#9e0142"),
        "sample_next": colors.HexColor("#f46d43"),
        "geologist_review": colors.HexColor("#74add1"),
        "low_priority": colors.HexColor("#313695"),
    }
    c.setFillColor(colors.HexColor("#f7f7f7"))
    c.rect(pad, 85, plot_w, plot_h, fill=1, stroke=1)
    for r in rows:
        c.setFillColor(zone_colors.get(r["field_action"], colors.gray))
        radius = 1.6 + 4.5 * r["company_probability"]
        c.circle(sx(r["longitude"]), sy(r["latitude"]), radius, fill=1, stroke=0)
    lx, ly = pad, 45
    c.setFont("Helvetica", 9)
    for zone, label in [
        ("drill_ready_review", "Drill-ready review"),
        ("sample_next", "Sample next"),
        ("geologist_review", "Geologist review"),
        ("low_priority", "Low priority"),
    ]:
        c.setFillColor(zone_colors[zone])
        c.circle(lx, ly, 5, fill=1, stroke=0)
        c.setFillColor(colors.black)
        c.drawString(lx + 10, ly - 3, label)
        lx += 126
    c.showPage()
    c.save()


def write_refs():
    refs = r"""@misc{usgsmrds,
  title = {Mineral Resources Data System (MRDS)},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/mrds/}
}

@misc{usgsgeochem,
  title = {National Geochemical Survey Database},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/geochem/}
}

@misc{usmin,
  title = {USMIN Mineral Deposit Database},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/usmin/}
}

@misc{usgsmagnetic,
  title = {Magnetic Anomaly Maps and Data for North America},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/magnetic/}
}

@misc{usgsgravity,
  title = {Bouguer Gravity Anomaly Grid for the Conterminous United States},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/gravity/bouguer/}
}

@misc{usgssgmc,
  title = {State Geologic Map Compilation},
  author = {{U.S. Geological Survey}},
  year = {2026},
  url = {https://mrdata.usgs.gov/geology/state/}
}

@inproceedings{elkan2008positive,
  title = {Learning Classifiers from Only Positive and Unlabeled Data},
  author = {Elkan, Charles and Noto, Keith},
  booktitle = {Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages = {213--220},
  year = {2008}
}

@book{friedman2009elements,
  title = {The Elements of Statistical Learning},
  author = {Hastie, Trevor and Tibshirani, Robert and Friedman, Jerome},
  year = {2009},
  publisher = {Springer}
}

@book{bonhamcarter1994gis,
  title = {Geographic Information Systems for Geoscientists: Modelling with GIS},
  author = {Bonham-Carter, Graeme F.},
  year = {1994},
  publisher = {Pergamon}
}
"""
    (MANUSCRIPT / "refs.bib").write_text(refs, encoding="utf-8")


def write_tex():
    metrics = read_json(RESULTS / "paper9_company_grade_forecast_metrics.json")
    decision_metrics = read_json(RESULTS / "paper9_company_decision_engine_metrics.json")
    transfer_metrics = read_json(RESULTS / "paper9_cross_state_transfer_metrics.json")
    geo_metrics = read_json(RESULTS / "paper9_geology_enhanced_transfer_metrics.json")
    province_metrics = read_json(RESULTS / "paper9_independent_province_transfer_metrics.json")
    magnetic_metrics = read_json(RESULTS / "paper9_full_magnetic_transfer_metrics.json")
    full_geo_metrics = read_json(RESULTS / "paper9_full_geology_fault_gravity_transfer_metrics.json")
    comp = metrics["comparison"]
    c0, c1, c2 = comp
    top5, top10, top20 = metrics["top5"], metrics["top10"], metrics["top20"]
    zones = metrics["field_action_counts"]
    zone_rates = metrics["field_action_known_positive_rates"]
    ports = {p["name"]: p for p in decision_metrics["portfolios"]}
    div75 = ports["diversified_75"]
    green50 = ports["greenfield_50"]
    brown50 = ports["brownfield_50"]
    drill50 = ports["drill_ready_50"]
    transfer = {r["test_state"]: r for r in transfer_metrics["summary"]}
    tn, ta, tc, tu = transfer["Nevada"], transfer["Arizona"], transfer["California"], transfer["Utah"]
    geo_rows = [r for r in geo_metrics["summary"] if r["feature_set"] == "ngetf_plus_geology_structure_geophysics"]
    geo = {r["test_state"]: r for r in geo_rows}
    gn, ga, gc, gu = geo["Nevada"], geo["Arizona"], geo["California"], geo["Utah"]
    province = {(r["train_province"], r["test_province"]): r for r in province_metrics["summary"]}
    wus_to_ak = province[("Western_US", "Alaska")]
    ak_to_wus = province[("Alaska", "Western_US")]
    mag_rows = [r for r in magnetic_metrics["summary"] if r["feature_set"] == "ngetf_plus_geology_plus_usgs_magnetic"]
    mag = {r["test_state"]: r for r in mag_rows}
    mn, ma, mc, mu = mag["Nevada"], mag["Arizona"], mag["California"], mag["Utah"]
    full_rows = [r for r in full_geo_metrics["summary"] if r["feature_set"] == "full_mapped_geology_fault_gravity_magnetic"]
    full = {r["test_state"]: r for r in full_rows}
    fn, fa, fc, fu = full["Nevada"], full["Arizona"], full["California"], full["Utah"]
    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref,float}}
\hypersetup{{hypertexnames=false}}
\usepackage{{authblk}}
\usepackage{{natbib}}

\title{{Uncertainty-Aware Machine Learning for Mineral Prospectivity Mapping: Predicting Where Critical Minerals and Gold Are Likely to Occur}}
\author[1]{{Jeffery Opoku}}
\author[2]{{David Banahene}}
\affil[1]{{The University of Texas Rio Grande Valley}}
\affil[2]{{Florida International University}}
\date{{}}

\begin{{document}}
\emergencystretch=2em
\maketitle

\begin{{abstract}}
Mineral exploration is expensive because most land has not been tested directly. A missing deposit record is therefore not the same as a true absence record. This paper develops an uncertainty-aware positive-unlabeled learning framework for gold prospectivity mapping using public United States Geological Survey data. The main method is the Non-Gold Evidence Transfer Field (NGETF). NGETF removes every gold- or Au-related record from the critical-mineral context layer, builds multi-scale spatial kernels from the remaining non-gold critical-mineral occurrences, and uses those kernels to rank grid cells by gold prospectivity. On a Nevada pilot grid with 4,392 cells, the conservative NGETF model obtains a quadrant-holdout AUC of {c0["quadrant_auc"]:.3f}. A fuller company-style model obtains a quadrant-holdout AUC of {c2["quadrant_auc"]:.3f}. Cross-state transfer tests train on three western states and forecast a fourth held-out state. We then add true public geoscience layers: {magnetic_metrics["magnetic_points_used_in_western_bbox"]} USGS magnetic-anomaly grid points, {full_geo_metrics["source_counts"]["gravity_points_used_in_western_bbox"]} gravity grid points, {full_geo_metrics["source_counts"]["sgmc_polygon_centroids_used"]} mapped SGMC lithology polygon representatives, and {full_geo_metrics["source_counts"]["sgmc_fault_lines_used"]} mapped fault traces. With these layers, held-out Arizona reaches AUC {fa["auc"]:.3f} and held-out Utah reaches AUC {fu["auc"]:.3f}. A harder independent-province test trains on the western United States and forecasts Alaska, reaching AUC {wus_to_ak["auc"]:.3f} and top-10 enrichment {wus_to_ak["top10_enrichment"]:.2f}. The model is a field-priority tool: it can help choose where to review, sample, or drill next, but it does not prove that gold is present.
\end{{abstract}}

\section{{Introduction}}
Mineral prospecting is a statistical problem with uneven labels. Some places have known deposits because people sampled, mapped, drilled, or mined them. Many other places have not been checked with the same effort. That means a map usually has positive examples and unlabeled examples, not clean positives and negatives.

This matters for machine learning. If every unlabeled cell is treated as a true non-deposit, the model may learn the history of exploration more than the geology. It may also look more certain than it should. A useful prospectivity model should therefore do three things. First, it should rank land, not pretend to prove mineral presence. Second, it should avoid leakage from features that already encode the target mineral. Third, it should report uncertainty in a way that a geologist or company can use.

This paper focuses on gold prospectivity in Nevada. The main question is: can non-gold critical-mineral context help predict where gold is more likely to occur? The word ``context'' is important. The method does not say that copper, lithium, cobalt, or other critical minerals cause gold. It asks whether their spatial pattern carries useful information about broader mineral-system structure.

We propose the Non-Gold Evidence Transfer Field, or NGETF. The method builds a transfer field from non-gold critical-mineral occurrences. Before the field is built, every gold-related record is removed from the context layer. The model is then trained as a positive-unlabeled learner and tested with spatial holdout validation.

\section{{Contributions}}
The paper makes seven contributions.
\begin{{enumerate}}
  \item It gives a leakage-aware way to use non-gold critical-mineral context for gold prospectivity mapping.
  \item It defines NGETF, a multi-scale transfer-field representation built from distances to non-gold mineral groups.
  \item It evaluates the model with spatial blocks and a coarse quadrant holdout, which are more realistic than random train-test splits for maps.
  \item It turns the model into a company-style forecast package with probabilities, uncertainty, field-action zones, and a top-100 target list.
  \item It adds a real MRDS-derived geology layer with structure, rock type, alteration, and geophysical context, then tests transfer to held-out states.
  \item It adds official public geoscience layers from SGMC, USGS magnetic anomaly data, and USGS gravity data.
  \item It adds an independent-province transfer test from the western United States to Alaska, plus a company-facing target list for new-region review.
\end{{enumerate}}

\section{{Data}}
We use public data from the United States Geological Survey: MRDS for mineral occurrences, the National Geochemical Survey for geochemical observations, and USMIN for mine and prospect features \citep{{usgsmrds,usgsgeochem,usmin}}. These data are useful because they are public, large, and reproducible. They are also imperfect. They reflect historical reporting, exploration effort, and database coverage.

The Nevada pilot grid contains 4,392 grid cells. A cell is labeled positive if the cell center is within 5 km of a known MRDS gold occurrence. The remaining cells are treated as unlabeled. They are not treated as confirmed gold absences.

The non-gold critical-mineral context layer is built from MRDS records after removing every record that mentions gold or Au. The strict audit removed 5,091 gold-related critical-mineral records and kept 5,480 non-gold critical-mineral context points. The kept context includes copper, lithium, nickel, cobalt, rare earth elements, graphite, uranium, manganese, and an all-critical-mineral layer.

We also build an MRDS-derived geology layer from non-gold records. This layer uses text fields such as ore control, host rock, associated rock, structure, tectonic setting, alteration, ore, and gangue. It creates distance features for fault/structure context, intrusive and plutonic rocks, volcanic rocks, carbonate and sedimentary rocks, metamorphic rocks, alteration, and geophysical-indicator terms such as magnetic, gravity, radiometric, resistivity, and induced-polarization language. Across Nevada, Arizona, California, and Utah, this step uses {geo_metrics["non_gold_geo_records_used"]} non-gold geology-context records from {geo_metrics["mrds_records_scanned"]} scanned MRDS records.

For the independent-province test, we rebuild a coarser grid for the western United States and Alaska using the same MRDS feature recipe. The western United States source pool contains {province_metrics["source_counts"]["Western_US"]["gold"]} gold records, {province_metrics["source_counts"]["Western_US"]["nongold_mineral"]} non-gold mineral-context records, and {province_metrics["source_counts"]["Western_US"]["geology"]} geology-context records. The Alaska source pool contains {province_metrics["source_counts"]["Alaska"]["gold"]} gold records, {province_metrics["source_counts"]["Alaska"]["nongold_mineral"]} non-gold mineral-context records, and {province_metrics["source_counts"]["Alaska"]["geology"]} geology-context records. This test is meant to mimic a company entering a new province with public data first, before paying for field campaigns.

Finally, we add one true raster geophysics layer for the western-state tests. We download the USGS North American magnetic anomaly XYZ grid and sample {magnetic_metrics["magnetic_points_used_in_western_bbox"]} grid points inside the western-state bounding box \citep{{usgsmagnetic}}. For each prospectivity cell, we compute the nearest magnetic anomaly, absolute anomaly, 25 km local mean, 25 km local standard deviation, and 50 km local range. These features are separate from the MRDS text-based geophysical indicators.

The final stress test adds mapped state-geologic and gravity layers. From the USGS State Geologic Map Compilation, we use {full_geo_metrics["source_counts"]["sgmc_polygon_centroids_used"]} mapped lithology polygon representative points and {full_geo_metrics["source_counts"]["sgmc_fault_lines_used"]} mapped fault traces \citep{{usgssgmc}}. From the USGS gravity grid, we sample {full_geo_metrics["source_counts"]["gravity_points_used_in_western_bbox"]} gravity points inside the western-state bounding box \citep{{usgsgravity}}. The mapped lithology layer uses distance to polygon representative points, not exact polygon containment. This is enough for a reproducible public-data stress test, but a company should use exact GIS polygon operations in production.

\section{{Problem Setup}}
Let \(s\) denote a grid cell. Let \(Y_s=1\) mean that the cell is gold-prospective under the observed public evidence. The target is not a proven ore body. It is a prospectivity label based on known occurrence data. The model estimates
\[
  p(s) = P(Y_s=1 \mid X_s),
\]
where \(X_s\) contains spatial evidence around cell \(s\).

The training set has two parts: \(P\), the set of known-positive cells, and \(U\), the set of unlabeled cells. The unlabeled set can contain both undiscovered positives and true low-prospectivity locations. This is the positive-unlabeled setting \citep{{elkan2008positive}}.

\section{{The NGETF Method}}
\subsection{{Transfer Field}}
For each non-gold mineral group \(m\), let \(d_m(s)\) be the distance in kilometers from cell \(s\) to the nearest occurrence of group \(m\). NGETF uses a set of spatial scales
\[
  \mathcal{{R}} = \{{5,10,25,50,100\}}\ \text{{km}}.
\]
For each scale \(r\), the transfer feature is
\[
  \phi_{{m,r}}(s) = \exp\{{-d_m(s)/r\}}.
\]
The model also uses an inverse-distance feature
\[
  \psi_m(s) = \frac{{1}}{{1+d_m(s)}}.
\]
The NGETF vector is therefore
\[
  T(s)=\left(\phi_{{m,r}}(s), \psi_m(s): m\in \mathcal{{M}}, r\in\mathcal{{R}}\right).
\]
In this study, \(T(s)\) has 54 features in the conservative model.

\subsection{{Why Multi-Scale Kernels Help}}
A single distance cutoff can miss useful structure. A 5 km kernel captures local evidence. A 100 km kernel captures broad district-level context. The model can learn how much each scale matters. This is useful for mineral systems because some signals are local while others are regional.

\subsection{{Positive-Unlabeled Fitting}}
We use bagged positive-unlabeled logistic models. Each base model uses all known positives and a random sample of unlabeled cells as provisional negatives. For base model \(b\), the fitted score is
\[
  \hat p_b(s) = \sigma\left(\alpha_b + \beta_b^\top Z(s)\right),
\]
where \(Z(s)\) is the chosen feature vector and \(\sigma(t)=1/(1+e^{{-t}})\). The final probability is the ensemble mean
\[
  \hat p(s)=\frac{{1}}{{B}}\sum_{{b=1}}^B \hat p_b(s).
\]
The model uncertainty is
\[
  \hat u(s)=
  \left[
  \frac{{1}}{{B-1}}\sum_{{b=1}}^B
  \left(\hat p_b(s)-\hat p(s)\right)^2
  \right]^{{1/2}}.
\]
This uncertainty is not a full Bayesian posterior. It is a practical instability score that shows whether the ranking depends strongly on which unlabeled cells were sampled as provisional negatives.

\subsection{{Company-Grade Forecast Score}}
For field use, we report a conservative company score. Let \(\hat p_C(s)\) be the conservative non-gold NGETF probability, and let \(\hat p_F(s)\) be the fuller model that also uses geochemistry, USMIN proximity, and sampling-support features. The company forecast is
\[
  \hat p_{{\mathrm{{company}}}}(s)
  =0.65\hat p_C(s)+0.35\hat p_F(s).
\]
The heavier weight on \(\hat p_C\) keeps the final score from being dominated by direct mining-feature proximity. The uncertainty score is the maximum of conservative ensemble uncertainty, full-model ensemble uncertainty, and the disagreement \(|\hat p_C(s)-\hat p_F(s)|\). This makes disagreement visible instead of hiding it.

\section{{Validation Design}}
Random splits are too easy for spatial data because nearby cells can share the same geology and exploration history. We therefore use two spatial validation designs.
\begin{{itemize}}
  \item Degree-block holdout leaves out groups of one-degree spatial blocks.
  \item Quadrant holdout leaves out one broad map quadrant at a time.
\end{{itemize}}
The quadrant holdout is the stricter test. It asks whether the learned spatial evidence transfers to a larger region, not just to nearby cells.

\section{{Validation Ladder}}
A reviewer should not judge this paper from one split or one map. The claim is tested in layers. Each layer answers a harder question than the one before it.

\begin{{table}}[H]
\centering
\caption{{Validation ladder. The purpose is not to make every metric increase. The purpose is to test whether the ranking remains useful under harder and more realistic settings.}}
\label{{tab:validation-ladder}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llll}}
\toprule
Validation layer & Main question & AUC pattern & Top-ranked-cell signal\\
\midrule
Nevada spatial holdout & Does non-gold context help inside one state? & Quadrant AUC {c0["quadrant_auc"]:.3f} & Top-10 enrichment {c0["top10_enrichment"]:.2f}x\\
Cross-state NGETF & Does the method transfer across western states? & 0.782--0.891 & 2.52x--6.70x\\
MRDS geology context & Does descriptive geology add value? & 0.787--0.926 & 2.56x--7.05x\\
USGS magnetic raster & Does true magnetic geophysics help? & 0.825--0.924 & 2.47x--6.31x\\
Mapped geology, faults, gravity & Does a richer public geoscience stack help? & 0.791--0.926 & 2.47x--7.05x\\
Western U.S. $\rightarrow$ Alaska & Does the recipe move to a new province? & {wus_to_ak["auc"]:.3f} & {wus_to_ak["top10_enrichment"]:.2f}x\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

This ladder is deliberately conservative. Some added layers help one province and hurt another. That is not treated as a failure to hide. It is part of the method: a company should test each evidence layer under blocked or province-transfer validation before using it for field decisions.

\section{{Results}}
\subsection{{Model Comparison}}
Table~\ref{{tab:model-comparison}} reports the main model comparison. The conservative NGETF model uses only non-gold critical-mineral transfer fields. The geochemical-support model adds geochemistry and sampling support. The full company model also uses USMIN mine/prospect proximity.

\begin{{table}}[H]
\centering
\caption{{Company-grade model comparison.}}
\label{{tab:model-comparison}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Model & Features & Full AUC & Quadrant AUC & Degree-block AUC & Top-10 enrich.\\
\midrule
Conservative NGETF & {c0["features"]} & {c0["full_auc"]:.3f} & {c0["quadrant_auc"]:.3f} & {c0["degree_block_auc"]:.3f} & {c0["top10_enrichment"]:.2f}\\
NGETF + geochem support & {c1["features"]} & {c1["full_auc"]:.3f} & {c1["quadrant_auc"]:.3f} & {c1["degree_block_auc"]:.3f} & {c1["top10_enrichment"]:.2f}\\
Full company model & {c2["features"]} & {c2["full_auc"]:.3f} & {c2["quadrant_auc"]:.3f} & {c2["degree_block_auc"]:.3f} & {c2["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The conservative model obtains a quadrant AUC of {c0["quadrant_auc"]:.3f}. This is the cleanest evidence that non-gold critical-mineral context carries usable information. The full company model reaches a quadrant AUC of {c2["quadrant_auc"]:.3f}, but that result should be read as a practical field model rather than a pure test of the NGETF idea.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\linewidth]{{../figures/paper9_company_model_comparison.pdf}}
\caption{{Spatial validation and enrichment for the company-grade model set.}}
\end{{figure}}

\subsection{{Field-Priority Forecast}}
The company score ranks the top 5 percent of cells at a known-positive rate of {top5["positive_rate"]:.3f}, the top 10 percent at {top10["positive_rate"]:.3f}, and the top 20 percent at {top20["positive_rate"]:.3f}. The overall known-positive rate is {top10["overall_positive_rate"]:.3f}. Thus, the top 10 percent of the map is enriched by {top10["enrichment"]:.2f} times relative to the map-wide rate.

This ranking is useful for screening because it narrows a large search space. It does not replace geology. A company would still need to check land access, structure, alteration, geophysics, geologic maps, assays, and field evidence.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.85\linewidth]{{../figures/paper9_company_grade_gold_forecast_map.pdf}}
\caption{{Company-grade forecast map. Red cells are high-priority review zones; orange cells need more sampling before stronger action; blue cells are lower-priority or expert-review zones.}}
\end{{figure}}

\subsection{{Decision Zones}}
The forecast creates four field-action zones. The drill-ready review zone contains {zones["drill_ready_review"]} cells and has a known-positive rate of {zone_rates["drill_ready_review"]:.3f}. The sample-next zone contains {zones["sample_next"]} cells and has a known-positive rate of {zone_rates["sample_next"]:.3f}. The low-priority zone contains {zones["low_priority"]} cells and has a known-positive rate of {zone_rates["low_priority"]:.3f}. These rates show that uncertainty can be used as a practical filter rather than only as a reporting statistic.

\section{{How a Geological Company Could Use the Output}}
The final output is a ranked table of grid cells with latitude, longitude, prospectivity score, uncertainty, confidence, and field-action label. A company can use this table in a simple workflow.
\begin{{enumerate}}
  \item Review the top-100 cells against geologic maps, claims, land status, and known districts.
  \item Send high-score, low-uncertainty cells to a geologist for drill-ready review.
  \item Send high-score, high-uncertainty cells to a sampling or mapping queue.
  \item Treat low-score, low-uncertainty cells as lower priority unless independent geological evidence says otherwise.
\end{{enumerate}}
This workflow is deliberately cautious. It uses the model to prioritize field effort, not to make final investment claims.

\section{{Exploration Decision Engine}}
The strongest practical output of the study is an exploration decision engine. The engine does not only sort cells by probability. It also penalizes unstable targets, gives a small bonus to frontier areas with weaker sampling support, and forces spatial diversity so a company does not spend its whole review budget on one tight cluster.

For each cell, the exploration utility index is
\[
  U(s)=100\left[
  0.72\hat p_{{\mathrm{{company}}}}(s)
  +0.18\hat p_{{\mathrm{{risk}}}}(s)
  +0.10 F(s)
  \right],
\]
where \(\hat p_{{\mathrm{{company}}}}(s)\) is the company prospectivity score, \(\hat p_{{\mathrm{{risk}}}}(s)\) is the uncertainty-penalized score, and \(F(s)\) is a frontier bonus based on sparse geochemical support. The weights are deliberately conservative: most of the score still comes from the prospectivity model, but uncertainty and field-information gaps are visible.

The engine produces four company-facing lists. The diversified list spreads targets across the map using a 20 km spacing rule. The greenfield list keeps only unlabeled cells at least 15 km away from known gold cells. The brownfield list keeps unlabeled cells near known gold districts. The drill-ready review list keeps high-score, low-uncertainty cells.

\begin{{table}}[H]
\centering
\caption{{Exploration decision-engine portfolios. Greenfield and brownfield lists are unlabeled by design, so their known-positive rate is not a discovery-rate estimate.}}
\label{{tab:decision-engine}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrr}}
\toprule
Portfolio & Targets & Known-positive rate & Avg. score & Avg. uncertainty\\
\midrule
Diversified 75-target package & {div75["targets"]} & {div75["known_positive_rate"]:.3f} & {div75["average_company_probability"]:.3f} & {div75["average_model_uncertainty"]:.3f}\\
Greenfield blind targets & {green50["targets"]} & {green50["known_positive_rate"]:.3f} & {green50["average_company_probability"]:.3f} & {green50["average_model_uncertainty"]:.3f}\\
Brownfield extension targets & {brown50["targets"]} & {brown50["known_positive_rate"]:.3f} & {brown50["average_company_probability"]:.3f} & {brown50["average_model_uncertainty"]:.3f}\\
Drill-ready review targets & {drill50["targets"]} & {drill50["known_positive_rate"]:.3f} & {drill50["average_company_probability"]:.3f} & {drill50["average_model_uncertainty"]:.3f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The validation-style diversified portfolio contains {div75["known_positive_count"]} known-positive cells among {div75["targets"]} spatially separated targets. The drill-ready review list contains {drill50["known_positive_count"]} known-positive cells among {drill50["targets"]} low-uncertainty targets. These numbers are not a promise of future discovery. They show that the engine can recover known gold areas while also giving a separate greenfield list for places that have not been labeled as known positives.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.85\linewidth]{{../figures/paper9_company_decision_engine_portfolio_map.pdf}}
\caption{{Diversified target portfolio produced by the exploration decision engine. Colored cells are selected targets; gray cells are modeled cells.}}
\end{{figure}}


\section{{New-Geography Transfer Test}}
A mining company often wants to move from a known region into a new district or state. A model that only works where it was trained is less useful. We therefore add a cross-state transfer test using MRDS records from Nevada, Arizona, California, and Utah. For each test, the model trains on three states and forecasts the fourth held-out state.

This is a harder test than an ordinary random split. The held-out state has different geography, different exploration history, and different mineral districts. The model must learn transferable spatial evidence rather than memorize one map.

\begin{{table}}[H]
\centering
\caption{{Cross-state transfer benchmark. Each row trains on the other three states and tests on the held-out state.}}
\label{{tab:transfer}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Held-out state & Test cells & Positive cells & AUC & Top-10 positive rate & Top-10 enrichment\\
\midrule
Nevada & {tn["test_cells"]} & {tn["test_positive_cells"]} & {tn["auc"]:.3f} & {tn["top10_known_positive_rate"]:.3f} & {tn["top10_enrichment"]:.2f}\\
Arizona & {ta["test_cells"]} & {ta["test_positive_cells"]} & {ta["auc"]:.3f} & {ta["top10_known_positive_rate"]:.3f} & {ta["top10_enrichment"]:.2f}\\
California & {tc["test_cells"]} & {tc["test_positive_cells"]} & {tc["auc"]:.3f} & {tc["top10_known_positive_rate"]:.3f} & {tc["top10_enrichment"]:.2f}\\
Utah & {tu["test_cells"]} & {tu["test_positive_cells"]} & {tu["auc"]:.3f} & {tu["top10_known_positive_rate"]:.3f} & {tu["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The transfer test is the strongest evidence that the method may help a company entering a new geography. In the held-out California test, the top 10 percent of ranked cells has a known-positive rate of {tc["top10_known_positive_rate"]:.3f}, compared with a state-wide rate of {tc["test_overall_known_positive_rate"]:.3f}. In the held-out Arizona test, the top 10 percent enrichment is {ta["top10_enrichment"]:.2f} times the state-wide rate. These are not discovery guarantees. They show that the ranking rule can recover known favorable areas even when the state being forecast was not used for training.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.9\linewidth]{{../figures/paper9_cross_state_transfer_benchmark.pdf}}
\caption{{Cross-state transfer benchmark. The model trains on three western states and forecasts the held-out state.}}
\end{{figure}}


\section{{Geology-Enhanced Transfer}}
The cross-state test above uses non-gold mineral-context fields. We next add a real geology layer derived from MRDS descriptive fields. The layer is not a full magnetic or gravity raster. It is a reproducible public-data layer built from structural, lithologic, alteration, and geophysical-indicator records. This makes the test closer to what a company would want, because target ranking should not depend on commodity context alone.

The geology-enhanced model adds 42 new features to the 60 NGETF transfer features. These features measure distance to seven non-gold geology classes: fault or structure, intrusive rocks, volcanic rocks, carbonate or sedimentary rocks, metamorphic rocks, alteration, and geophysical indicators.

\begin{{table}}[H]
\centering
\caption{{Geology-enhanced cross-state transfer benchmark. The model trains on three states and tests on the held-out state.}}
\label{{tab:geo-transfer}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Held-out state & Test cells & Positive cells & AUC & Top-10 positive rate & Top-10 enrichment\\
\midrule
Nevada & {gn["test_cells"]} & {gn["test_positive_cells"]} & {gn["auc"]:.3f} & {gn["top10_known_positive_rate"]:.3f} & {gn["top10_enrichment"]:.2f}\\
Arizona & {ga["test_cells"]} & {ga["test_positive_cells"]} & {ga["auc"]:.3f} & {ga["top10_known_positive_rate"]:.3f} & {ga["top10_enrichment"]:.2f}\\
California & {gc["test_cells"]} & {gc["test_positive_cells"]} & {gc["auc"]:.3f} & {gc["top10_known_positive_rate"]:.3f} & {gc["top10_enrichment"]:.2f}\\
Utah & {gu["test_cells"]} & {gu["test_positive_cells"]} & {gu["auc"]:.3f} & {gu["top10_known_positive_rate"]:.3f} & {gu["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The geology-enhanced layer improves some transfer tests strongly. In Utah, the held-out AUC rises to {gu["auc"]:.3f}, and the top-10 enrichment rises to {gu["top10_enrichment"]:.2f} times the state-wide rate. In Arizona, the held-out AUC rises to {ga["auc"]:.3f}. In California, the AUC is lower than the NGETF-only transfer test, but the top-10 enrichment rises to {gc["top10_enrichment"]:.2f}. This mixed result is useful. It shows that the extra geology layer is not just inflating every metric; it changes the ranking in ways that help some field-screening tasks more than others.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.9\linewidth]{{../figures/paper9_geology_enhanced_transfer_benchmark.pdf}}
\caption{{Geology-enhanced cross-state transfer benchmark using structural, lithologic, alteration, and geophysical-indicator layers derived from non-gold MRDS records.}}
\end{{figure}}

\section{{Full Magnetic Raster Stress Test}}
The MRDS-derived geophysical indicators above come from descriptive text. To make the paper harder to dismiss, we also add one true gridded geophysics layer. We sample the USGS North American magnetic anomaly XYZ grid into the western-state prospectivity grid \citep{{usgsmagnetic}}. The sampled features are nearest magnetic anomaly, absolute anomaly, 25 km local mean, 25 km local standard deviation, and 50 km local range.

\begin{{table}}[H]
\centering
\caption{{Transfer test after adding the full USGS magnetic-anomaly raster. The result is mixed, which is useful: magnetic data help some held-out states more than others.}}
\label{{tab:magnetic-transfer}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Held-out state & Test cells & Positive cells & AUC & Top-10 positive rate & Top-10 enrichment\\
\midrule
Nevada & {mn["test_cells"]} & {mn["test_positive_cells"]} & {mn["auc"]:.3f} & {mn["top10_known_positive_rate"]:.3f} & {mn["top10_enrichment"]:.2f}\\
Arizona & {ma["test_cells"]} & {ma["test_positive_cells"]} & {ma["auc"]:.3f} & {ma["top10_known_positive_rate"]:.3f} & {ma["top10_enrichment"]:.2f}\\
California & {mc["test_cells"]} & {mc["test_positive_cells"]} & {mc["auc"]:.3f} & {mc["top10_known_positive_rate"]:.3f} & {mc["top10_enrichment"]:.2f}\\
Utah & {mu["test_cells"]} & {mu["test_positive_cells"]} & {mu["auc"]:.3f} & {mu["top10_known_positive_rate"]:.3f} & {mu["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The magnetic raster improves the Nevada held-out AUC to {mn["auc"]:.3f} and the Utah held-out AUC to {mu["auc"]:.3f}. It also raises Arizona top-10 enrichment to {ma["top10_enrichment"]:.2f}. It does not improve every state: California AUC drops to {mc["auc"]:.3f}. This is a good warning for field use. Geophysics should be tested province by province instead of added blindly.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.9\linewidth]{{../figures/paper9_full_magnetic_transfer_benchmark.pdf}}
\caption{{Cross-state transfer after sampling the official USGS magnetic-anomaly raster into the western-state grid.}}
\end{{figure}}

\section{{Mapped Geology, Fault, and Gravity Stress Test}}
The final western-state stress test adds three harder public-data layers: mapped SGMC lithology polygons, mapped SGMC fault traces, and the USGS gravity grid. This is closer to a company workflow because prospectivity mapping should use mapped geology and potential-field data, not only occurrence databases.

\begin{{table}}[H]
\centering
\caption{{Cross-state transfer after adding mapped SGMC lithology, mapped SGMC faults, USGS gravity, and USGS magnetic features.}}
\label{{tab:full-geology-gravity}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Held-out state & Test cells & Positive cells & AUC & Top-10 positive rate & Top-10 enrichment\\
\midrule
Nevada & {fn["test_cells"]} & {fn["test_positive_cells"]} & {fn["auc"]:.3f} & {fn["top10_known_positive_rate"]:.3f} & {fn["top10_enrichment"]:.2f}\\
Arizona & {fa["test_cells"]} & {fa["test_positive_cells"]} & {fa["auc"]:.3f} & {fa["top10_known_positive_rate"]:.3f} & {fa["top10_enrichment"]:.2f}\\
California & {fc["test_cells"]} & {fc["test_positive_cells"]} & {fc["auc"]:.3f} & {fc["top10_known_positive_rate"]:.3f} & {fc["top10_enrichment"]:.2f}\\
Utah & {fu["test_cells"]} & {fu["test_positive_cells"]} & {fu["auc"]:.3f} & {fu["top10_known_positive_rate"]:.3f} & {fu["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The full public-geoscience model improves three of the four western-state tests. Nevada reaches AUC {fn["auc"]:.3f}, Arizona reaches AUC {fa["auc"]:.3f}, and Utah reaches AUC {fu["auc"]:.3f}. Utah's top-10 enrichment is {fu["top10_enrichment"]:.2f}. California weakens to AUC {fc["auc"]:.3f}. This matters. It means more data are not automatically better. A practical exploration team should test each evidence layer under blocked or province-transfer validation before trusting it.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.9\linewidth]{{../figures/paper9_full_geology_fault_gravity_transfer_benchmark.pdf}}
\caption{{Cross-state transfer after adding mapped state-geology polygons, mapped fault traces, gravity, and magnetic features.}}
\end{{figure}}

\section{{Independent Province Transfer}}
The cross-state tests above are useful, but they still stay inside the western United States. A harder question is whether the same recipe can move into a different gold province. We therefore add an independent-province test using Alaska. The model builds one common feature set from non-gold mineral context, structure, rock-type context, alteration, and geophysical-indicator terms. It then trains in one province and forecasts the other.

The forward company-use case is western United States to Alaska. This is closer to the question a company would ask when entering a new region: given public evidence and known mineral-system context elsewhere, which cells in the new province should be checked first? We use a coarser grid with a {province_metrics["grid_step_degrees"]:.2f}-degree step and label a cell as known-positive when it lies within {province_metrics["positive_radius_km"]:.0f} km of an MRDS gold record. The model has {province_metrics["feature_count"]} transfer features.

\begin{{table}}[H]
\centering
\caption{{Independent-province transfer test. The model trains in one province and forecasts the other.}}
\label{{tab:independent-province}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Train province $\rightarrow$ test province & Test cells & Positive cells & AUC & Top-10 positive rate & Top-10 enrichment\\
\midrule
Western United States $\rightarrow$ Alaska & {wus_to_ak["test_cells"]} & {wus_to_ak["test_positive_cells"]} & {wus_to_ak["auc"]:.3f} & {wus_to_ak["top10_known_positive_rate"]:.3f} & {wus_to_ak["top10_enrichment"]:.2f}\\
Alaska $\rightarrow$ Western United States & {ak_to_wus["test_cells"]} & {ak_to_wus["test_positive_cells"]} & {ak_to_wus["auc"]:.3f} & {ak_to_wus["top10_known_positive_rate"]:.3f} & {ak_to_wus["top10_enrichment"]:.2f}\\
\bottomrule
\end{{tabular}}
}}
\end{{table}}

The western-United-States-to-Alaska test reaches an AUC of {wus_to_ak["auc"]:.3f}. The top 10 percent of Alaska cells has a known-positive rate of {wus_to_ak["top10_known_positive_rate"]:.3f}, compared with an Alaska-wide rate of {wus_to_ak["test_overall_known_positive_rate"]:.3f}. This is a {wus_to_ak["top10_enrichment"]:.2f}-fold enrichment. This result does not mean the top cells contain economic deposits. It means the method can recover known favorable areas in a province that was not used for training.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.9\linewidth]{{../figures/paper9_independent_province_transfer.pdf}}
\caption{{Independent-province transfer benchmark. The forward company-use case trains on the western United States and forecasts Alaska.}}
\end{{figure}}

\section{{Company Deployment Recipe}}
A company can follow the method in a staged way. First, choose a target province and make a grid. Second, remove all records that mention the target commodity from the context layers, so the model cannot simply rediscover the known commodity layer. Third, build non-target mineral-context features, mapped lithology features, mapped fault-distance features, gravity and magnetic features, geochemical support features, and mine-proximity support features. Fourth, train the model in a source region with known positives and unlabeled cells. Fifth, forecast the new province and rank cells by a risk-adjusted score. Sixth, send the highest-ranked cells to a geologist for map review, claim review, remote sensing, geophysical interpretation, sampling, and field checks.

The same pipeline can use stronger geophysics when those files are available. This paper now includes public magnetic and gravity grids, but a production deployment should go further: exact polygon containment for mapped geology, fault line density, distance to fault intersections, gravity and magnetic gradients, regional anomaly percentiles, and expert-defined deposit-model layers. These features should be added before a costly field decision, then tested with the same blocked and independent-province validation used here.

\section{{Limitations}}
The study has important limits. MRDS and USMIN are historical databases, so the model may partly learn where people have already looked. The positive labels are occurrence-based, not economic reserve labels. The unlabeled cells may contain undiscovered deposits. The mapped geology, fault, gravity, and magnetic layers make the study much closer to a real exploration workflow, but the implementation is still a public-data prototype. Mapped lithology is represented by polygon representative points rather than exact polygon containment. Fault distance is based on sampled fault traces rather than full structural interpretation. A company should add local geologic maps, proprietary surveys, assays, remote sensing, land status, and expert review before expensive field decisions.

The result is also geographically limited. The independent-province test with Alaska is much harder than the Nevada-only pilot, but it still uses public occurrence data and a coarse grid. Alaska has specialized mineral databases and local geologic knowledge that should be added in a production study. A company should retrain, recalibrate, and field-check the model before using it in a new mineral province.

The method would be weakened by three findings. First, if the top-ranked cells fail to recover known favorable areas under blocked or province-transfer validation, the ranking is not useful. Second, if adding mapped geology, faults, gravity, or magnetics repeatedly lowers held-out performance, those layers should not be included for that province. Third, if field checking shows that high-ranked unlabeled cells are mostly artifacts of old exploration density, then the model is learning reporting bias rather than prospectivity. These are practical falsification checks, and they should be repeated whenever the method is moved to a new mineral system.

\section{{Reproducibility}}
All data used here are public USGS data sources \citep{{usgsmrds,usgsgeochem,usmin,usgsmagnetic,usgsgravity,usgssgmc}}. The project folder contains the processed grids, model scripts, validation outputs, forecast tables, and target lists. The main company-grade outputs are:
\begin{{itemize}}
  \item \texttt{{results/paper9\_company\_grade\_gold\_forecast.csv}};
  \item \texttt{{results/paper9\_top100\_field\_targets.csv}};
  \item \texttt{{results/paper9\_company\_model\_comparison.csv}};
  \item \texttt{{results/paper9\_company\_grade\_forecast\_metrics.json}}.
  \item \texttt{{results/paper9\_diversified\_75\_target\_portfolio.csv}};
  \item \texttt{{results/paper9\_greenfield\_50\_blind\_targets.csv}};
  \item \texttt{{results/paper9\_brownfield\_50\_extension\_targets.csv}};
  \item \texttt{{results/paper9\_cross\_state\_transfer\_summary.csv}};
  \item \texttt{{results/paper9\_cross\_state\_new\_region\_target\_portfolio.csv}};
  \item \texttt{{results/paper9\_geology\_enhanced\_transfer\_summary.csv}};
  \item \texttt{{results/paper9\_geology\_enhanced\_new\_region\_targets.csv}}.
  \item \texttt{{results/paper9\_full\_magnetic\_transfer\_summary.csv}};
  \item \texttt{{results/paper9\_full\_geology\_fault\_gravity\_transfer\_summary.csv}};
  \item \texttt{{results/paper9\_independent\_province\_transfer\_summary.csv}};
  \item \texttt{{results/paper9\_alaska\_new\_province\_targets.csv}}.
\end{{itemize}}

\section{{Conclusion}}
NGETF gives a leakage-aware way to use non-gold critical-mineral context for gold prospectivity mapping. In the Nevada pilot, the conservative transfer-field model generalizes under spatial holdout and the company-grade forecast strongly enriches the top-ranked cells for known gold occurrences. The cross-state and Alaska transfer tests show that the same recipe can be tested outside the original training map. The strongest practical value is not a claim of discovery. It is a ranked, uncertainty-aware field-priority layer that can help exploration teams decide where to look next.

\bibliographystyle{{plainnat}}
\bibliography{{refs}}
\end{{document}}
"""
    (MANUSCRIPT / "main.tex").write_text(tex, encoding="utf-8")


def compile_tex():
    for cmd in [
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ]:
        subprocess.run(cmd, cwd=str(MANUSCRIPT), check=False, timeout=120)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    make_company_comparison_pdf()
    make_company_map_pdf()
    write_refs()
    write_tex()
    compile_tex()
    print(MANUSCRIPT / "main.pdf")
    print(FIGURES / "paper9_company_model_comparison.pdf")
    print(FIGURES / "paper9_company_grade_gold_forecast_map.pdf")


if __name__ == "__main__":
    main()
