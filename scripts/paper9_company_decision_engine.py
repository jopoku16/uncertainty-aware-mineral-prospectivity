import csv
import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


PROJECT = Path(r"C:\Users\19565\Desktop\Statistical Paper 9\mineral_prospectivity_mapping")
GRID = PROJECT / "data" / "processed" / "nevada_gold_pu_grid_nonleaky_real_layers.csv"
FORECAST = PROJECT / "results" / "paper9_company_grade_gold_forecast.csv"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
NOTES = PROJECT / "data" / "notes"


def parse_float(value, default=None):
    try:
        if value is None:
            return default
        text = str(value).strip().replace("<", "").replace(">", "").replace("=", "")
        if not text or text.lower() in {"nan", "none", "null"}:
            return default
        return float(text)
    except ValueError:
        return default


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values):
    clean = sorted(v for v in values if v is not None and math.isfinite(v))
    if not clean:
        return {}
    out = {}
    n = len(clean)
    for i, value in enumerate(clean, 1):
        out[value] = i / n
    return out


def rank_values(rows, column, reverse=False):
    vals = [parse_float(r.get(column)) for r in rows]
    pairs = [(v, i) for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
    pairs.sort(reverse=reverse)
    ranks = [0.5] * len(rows)
    if not pairs:
        return ranks
    for rank, (_, i) in enumerate(pairs, 1):
        ranks[i] = rank / len(pairs)
    return ranks


def distance_km(a, b):
    lat1 = math.radians(float(a["latitude"]))
    lat2 = math.radians(float(b["latitude"]))
    dlat = lat2 - lat1
    dlon = math.radians(float(b["longitude"]) - float(a["longitude"]))
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def diversify(rows, n=50, min_distance_km=20.0):
    selected = []
    for row in rows:
        if all(distance_km(row, prev) >= min_distance_km for prev in selected):
            selected.append(row)
        if len(selected) >= n:
            break
    return selected


def clean_group_name(column):
    return (
        column.replace("distance_to_nongold_", "")
        .replace("_km", "")
        .replace("_", " ")
    )


def evidence_sentence(row):
    dist_cols = [c for c in row if c.startswith("distance_to_nongold_")]
    nearest = []
    for col in dist_cols:
        value = parse_float(row.get(col))
        if value is not None and value < 999:
            nearest.append((value, clean_group_name(col)))
    nearest.sort()
    parts = [f"{name} at {value:.1f} km" for value, name in nearest[:3]]

    geo_cols = ["nearest_AS_ICP40", "nearest_CU_ICP40", "nearest_SB_ICP40", "nearest_HG_AA", "nearest_ZN_ICP40", "nearest_MN_ICP40"]
    geos = []
    for col in geo_cols:
        value = parse_float(row.get(col))
        if value is not None:
            geos.append((abs(value), col.replace("nearest_", "").replace("_", " ")))
    geos.sort(reverse=True)
    geo_text = ", ".join(name for _, name in geos[:2])

    mineral_text = "; ".join(parts) if parts else "non-gold mineral context is distant"
    if geo_text:
        return f"Close non-gold context: {mineral_text}. Strong nearby geochemical fields: {geo_text}."
    return f"Close non-gold context: {mineral_text}."


def action_label(row):
    p = float(row["company_probability"])
    u = float(row["model_uncertainty"])
    dist_gold = parse_float(row.get("distance_to_nearest_gold_km"), 9999.0)
    if p >= 0.70 and u <= 0.025:
        return "priority_drill_review"
    if p >= 0.62 and dist_gold > 15:
        return "greenfield_followup"
    if p >= 0.62:
        return "brownfield_extension"
    if p >= 0.55:
        return "sample_and_map"
    return "watchlist"


def build_rows():
    grid = {r["grid_id"]: r for r in read_csv(GRID)}
    forecast = read_csv(FORECAST)
    rows = []
    support_ranks = rank_values([grid[r["grid_id"]] for r in forecast], "distance_to_nearest_geochem_sample_km")
    for i, pred in enumerate(forecast):
        base = grid[pred["grid_id"]]
        row = dict(base)
        row.update(pred)
        p = float(row["company_probability"])
        u = float(row["model_uncertainty"])
        uncertainty_penalty = min(1.0, u / 0.05)
        frontier_bonus = support_ranks[i]
        risk_adjusted = p * (1.0 - 0.55 * uncertainty_penalty)
        utility = 100.0 * (0.72 * p + 0.18 * risk_adjusted + 0.10 * frontier_bonus)
        row["risk_adjusted_probability"] = round(risk_adjusted, 6)
        row["frontier_bonus"] = round(frontier_bonus, 6)
        row["exploration_utility_index"] = round(utility, 3)
        row["company_decision"] = action_label(row)
        row["evidence_summary"] = evidence_sentence(row)
        row["distance_to_nearest_gold_km"] = round(parse_float(row.get("distance_to_nearest_gold_km"), 9999.0), 3)
        rows.append(row)
    rows.sort(key=lambda r: (float(r["exploration_utility_index"]), float(r["company_probability"])), reverse=True)
    return rows


def keep_fields(row, rank):
    fields = {
        "rank": rank,
        "grid_id": row["grid_id"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "company_probability": row["company_probability"],
        "risk_adjusted_probability": row["risk_adjusted_probability"],
        "model_uncertainty": row["model_uncertainty"],
        "field_confidence": row["field_confidence"],
        "exploration_utility_index": row["exploration_utility_index"],
        "company_decision": row["company_decision"],
        "known_gold_positive": row["known_gold_positive"],
        "distance_to_nearest_gold_km": row["distance_to_nearest_gold_km"],
        "distance_to_nearest_geochem_sample_km": row["distance_to_nearest_geochem_sample_km"],
        "evidence_summary": row["evidence_summary"],
    }
    return fields


def portfolio(rows, n, min_distance_km, predicate):
    candidates = [r for r in rows if predicate(r)]
    chosen = diversify(candidates, n=n, min_distance_km=min_distance_km)
    return [keep_fields(r, i) for i, r in enumerate(chosen, 1)]


def portfolio_metrics(name, rows):
    if not rows:
        return {"name": name, "targets": 0}
    positives = sum(int(r["known_gold_positive"]) for r in rows)
    avg_score = sum(float(r["company_probability"]) for r in rows) / len(rows)
    avg_utility = sum(float(r["exploration_utility_index"]) for r in rows) / len(rows)
    avg_unc = sum(float(r["model_uncertainty"]) for r in rows) / len(rows)
    return {
        "name": name,
        "targets": len(rows),
        "known_positive_count": positives,
        "known_positive_rate": positives / len(rows),
        "average_company_probability": avg_score,
        "average_exploration_utility_index": avg_utility,
        "average_model_uncertainty": avg_unc,
    }


def draw_portfolio_map(rows, out_pdf):
    c = canvas.Canvas(str(out_pdf), pagesize=letter)
    w, h = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(w / 2, h - 38, "Diversified Gold Exploration Target Portfolio")
    pad = 58
    plot_w, plot_h = w - 2 * pad, h - 130
    min_lat, max_lat = min(float(r["latitude"]) for r in rows), max(float(r["latitude"]) for r in rows)
    min_lon, max_lon = min(float(r["longitude"]) for r in rows), max(float(r["longitude"]) for r in rows)

    def sx(lon):
        return pad + (float(lon) - min_lon) / (max_lon - min_lon) * plot_w

    def sy(lat):
        return 85 + (float(lat) - min_lat) / (max_lat - min_lat) * plot_h

    colors_by_decision = {
        "priority_drill_review": colors.HexColor("#9e0142"),
        "greenfield_followup": colors.HexColor("#f46d43"),
        "brownfield_extension": colors.HexColor("#d73027"),
        "sample_and_map": colors.HexColor("#74add1"),
        "watchlist": colors.HexColor("#313695"),
    }
    c.setFillColor(colors.HexColor("#f7f7f7"))
    c.rect(pad, 85, plot_w, plot_h, fill=1, stroke=1)
    for row in rows:
        c.setFillColor(colors.HexColor("#d6d6d6"))
        c.circle(sx(row["longitude"]), sy(row["latitude"]), 1.8, fill=1, stroke=0)
    top = [r for r in rows if int(r.get("portfolio_rank", 9999)) <= 75]
    for row in top:
        c.setFillColor(colors_by_decision.get(row["company_decision"], colors.black))
        radius = 3.5 + 3.5 * float(row["company_probability"])
        c.circle(sx(row["longitude"]), sy(row["latitude"]), radius, fill=1, stroke=0)
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.black)
    c.drawString(pad, 55, "Colored circles show the diversified top-75 portfolio. Gray dots show all modeled cells.")
    c.showPage()
    c.save()


def main():
    for p in [RESULTS, FIGURES, NOTES]:
        p.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    for i, row in enumerate(rows, 1):
        row["portfolio_rank"] = i

    master_path = RESULTS / "paper9_exploration_decision_engine_all_cells.csv"
    write_csv(master_path, [keep_fields(r, i) for i, r in enumerate(rows, 1)])

    diversified = portfolio(rows, 75, 20.0, lambda r: float(r["company_probability"]) >= 0.55)
    greenfield = portfolio(
        rows,
        50,
        20.0,
        lambda r: int(r["known_gold_positive"]) == 0
        and float(r["distance_to_nearest_gold_km"]) >= 15.0
        and float(r["company_probability"]) >= 0.55,
    )
    brownfield = portfolio(
        rows,
        50,
        12.0,
        lambda r: int(r["known_gold_positive"]) == 0
        and 5.0 <= float(r["distance_to_nearest_gold_km"]) < 15.0
        and float(r["company_probability"]) >= 0.55,
    )
    drill_ready = portfolio(rows, 50, 10.0, lambda r: r["company_decision"] == "priority_drill_review")

    paths = {
        "all_cells": master_path,
        "diversified_75": RESULTS / "paper9_diversified_75_target_portfolio.csv",
        "greenfield_50": RESULTS / "paper9_greenfield_50_blind_targets.csv",
        "brownfield_50": RESULTS / "paper9_brownfield_50_extension_targets.csv",
        "drill_ready_50": RESULTS / "paper9_drill_ready_50_review_targets.csv",
    }
    write_csv(paths["diversified_75"], diversified)
    write_csv(paths["greenfield_50"], greenfield)
    write_csv(paths["brownfield_50"], brownfield)
    write_csv(paths["drill_ready_50"], drill_ready)

    metrics = {
        "purpose": "Exploration decision engine for company-style gold target prioritization",
        "warning": "This ranks field targets. It is not a discovery claim and not a substitute for geological review.",
        "utility_formula": "100 * (0.72*company_probability + 0.18*risk_adjusted_probability + 0.10*frontier_bonus)",
        "portfolios": [
            portfolio_metrics("diversified_75", diversified),
            portfolio_metrics("greenfield_50", greenfield),
            portfolio_metrics("brownfield_50", brownfield),
            portfolio_metrics("drill_ready_50", drill_ready),
        ],
        "files": {k: str(v) for k, v in paths.items()},
    }
    metrics_path = RESULTS / "paper9_company_decision_engine_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    map_rows = []
    rank_lookup = {r["grid_id"]: r["rank"] for r in diversified}
    for row in rows:
        row = dict(row)
        row["portfolio_rank"] = rank_lookup.get(row["grid_id"], 9999)
        map_rows.append(row)
    map_path = FIGURES / "paper9_company_decision_engine_portfolio_map.pdf"
    draw_portfolio_map(map_rows, map_path)

    note = f"""# Company Decision Engine

This is the strongest practical layer added to Paper 9.

It converts the NGETF gold prospectivity model into target portfolios a geological company could review:

- a diversified 75-target land package;
- a 50-target greenfield list away from known gold cells;
- a 50-target brownfield extension list near known districts;
- a 50-target drill-ready review list;
- a plain-English evidence reason for every ranked target.

The score is still decision support. It does not prove gold presence. It helps a company decide where to review, sample, map, or drill next.

```json
{json.dumps(metrics, indent=2)}
```
"""
    note_path = NOTES / "company_decision_engine.md"
    note_path.write_text(note, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(map_path)


if __name__ == "__main__":
    main()
