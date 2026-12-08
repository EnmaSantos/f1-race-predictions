"""Generate the standalone interactive HTML report for the 2026 F1 Season Review."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.offline

from .charts import build_all_season_figures
from .config import (
    MANIFEST_PATH,
    REPORT_HTML_PATH,
    TEAM_COLORS,
)


def _render_sortable_table(
    table_id: str,
    caption: str,
    columns: list[dict[str, str]],
    rows: list[dict[str, Any]],
    drilldown_col: str | None = None,
    drilldown_kind: str = "driver",
) -> str:
    """Render an accessible, sortable, sticky-header HTML data table."""
    header_cells = []
    for col in columns:
        key = col["key"]
        label = escape(col["label"])
        dtype = col.get("type", "text")
        sortable = col.get("sortable", True)
        if sortable:
            header_cells.append(
                f'<th scope="col" data-type="{dtype}">'
                f'<button type="button" commandfor="{escape(table_id)}" command="--sort" aria-description="Sortable">{label}</button>'
                f"</th>"
            )
        else:
            header_cells.append(f'<th scope="col">{label}</th>')

    body_rows = []
    for row in rows:
        tds = []
        for idx, col in enumerate(columns):
            key = col["key"]
            raw = row.get(key, "")
            fmt = col.get("format")
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                disp = "—"
                data_val = ""
            elif fmt == "int":
                disp = f"{int(round(float(raw)))}"
                data_val = f"{float(raw)}"
            elif fmt == "f1":
                disp = f"{float(raw):.1f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "f2":
                disp = f"{float(raw):.2f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "f3":
                disp = f"{float(raw):.3f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "signed1":
                disp = f"{float(raw):+.1f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "signed2":
                disp = f"{float(raw):+.2f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "signed3":
                disp = f"{float(raw):+.3f}"
                data_val = f"{float(raw):.6f}"
            elif fmt == "pct1":
                disp = f"{float(raw) * 100:.1f}%"
                data_val = f"{float(raw):.6f}"
            else:
                disp = escape(str(raw))
                data_val = escape(str(raw))

            if drilldown_col and key == drilldown_col and disp != "—":
                content = f'<button type="button" class="drill-btn" data-kind="{drilldown_kind}" data-entity="{escape(str(raw))}">{disp}</button>'
            else:
                content = disp

            if idx == 0:
                tds.append(f'<th scope="row" data-value="{data_val}">{content}</th>')
            else:
                tds.append(f'<td data-value="{data_val}">{content}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    cap_id = f"{table_id}-caption"
    return (
        f'<div tabindex="0" role="region" aria-labelledby="{cap_id}" class="table-wrapper">'
        f'<table id="{escape(table_id)}" class="data-table">'
        f'<caption id="{cap_id}">{escape(caption)}</caption>'
        f'<thead><tr>{"".join(header_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        f"</table></div>"
    )


def _explorer_payload(analytics: dict[str, Any]) -> dict[str, Any]:
    """Serialize row-level season records and summaries for the interactive Explorer."""
    clean = analytics["driver_weekend_clean"].sort_values(["round_num", "grid_position_num"])
    clean_records = []
    for r in clean.itertuples(index=False):
        clean_records.append(
            {
                "round": int(r.round_num),
                "gp": str(r.grand_prix),
                "date": str(r.race_date)[:10],
                "third": str(r.calendar_third),
                "driver": str(r.driver),
                "code": str(r.driver_code),
                "team": str(r.team),
                "qual_raw": str(r.qualifying_position_raw or "—"),
                "qual_num": int(r.qualifying_position_num) if pd.notna(r.qualifying_position_num) else None,
                "q1_raw": str(r.q1_raw or "—"),
                "q1_gap": round(float(r.q1_gap_pct), 3) if pd.notna(r.q1_gap_pct) else None,
                "grid": int(r.grid_position_num) if pd.notna(r.grid_position_num) else None,
                "pit_lane": bool(r.is_pit_lane_start),
                "race_raw": str(r.race_classification_raw),
                "race_num": int(r.race_classification_num) if pd.notna(r.race_classification_num) else None,
                "status": str(r.race_time_gap_or_status),
                "took_flag": bool(r.took_flag),
                "is_dns": bool(r.is_dns),
                "is_dnf": bool(r.is_retirement),
                "gp_pts": float(r.race_points_num),
                "sprint_raw": str(r.sprint_classification_raw or "—"),
                "sprint_pts": float(r.sprint_points_num) if pd.notna(r.sprint_points_num) else None,
            }
        )

    team_rows = []
    for r in analytics["team_sunday_trends"].sort_values(["team", "round_num"]).itertuples(index=False):
        team_rows.append(
            {
                "round": int(r.round_num),
                "gp": str(r.grand_prix),
                "team": str(r.team),
                "q1_gap": round(float(r.team_q1_gap_pct), 3) if pd.notna(r.team_q1_gap_pct) else None,
                "gp_pts": float(r.team_gp_points),
                "sprint_pts": float(r.team_sprint_points),
                "total_pts": float(r.team_total_points),
                "med_pos": float(r.team_median_race_pos) if pd.notna(r.team_median_race_pos) else None,
                "trail5_pts": round(float(r.trailing5_gp_points_mean), 2) if pd.notna(r.trailing5_gp_points_mean) else None,
            }
        )

    driver_meta = {}
    dq_map = analytics["driver_q1_improvement"].set_index("driver").to_dict("index")
    dc_map = analytics["driver_consistency"].set_index("driver").to_dict("index")
    ds_map = analytics["driver_standings"].set_index("driver").to_dict("index")
    for drv, ds in ds_map.items():
        dq = dq_map.get(drv, {})
        dc = dc_map.get(drv, {})
        driver_meta[drv] = {
            "code": ds["driver_code"],
            "teams": ds["teams_driven"],
            "rank": int(ds["championship_rank"]),
            "total_pts": int(ds["total_points"]),
            "gp_pts": int(ds["gp_points"]),
            "sprint_pts": int(ds["sprint_points"]),
            "wins": int(ds["gp_wins"]),
            "podiums": int(ds["gp_podiums"]),
            "starts": int(ds["starts"]),
            "classified": int(ds["classified_finishes"]),
            "dnfs": int(ds["retirements"]),
            "dns": int(ds["nonstarts"]),
            "q1_n": int(dq.get("n_q1_valid", 0)),
            "q1_slope": round(float(dq["q1_closed_pp10"]), 3) if pd.notna(dq.get("q1_closed_pp10")) else None,
            "eligible_q1": bool(dq.get("eligible_award", False)),
            "race_iqr": round(float(dc["race_pos_iqr"]), 2) if pd.notna(dc.get("race_pos_iqr")) else None,
            "q1_iqr": round(float(dc["q1_gap_iqr"]), 3) if pd.notna(dc.get("q1_gap_iqr")) else None,
        }

    team_meta = {}
    tq_map = analytics["team_q1_improvement"].set_index("team").to_dict("index")
    cs_map = analytics["constructor_standings"].set_index("team").to_dict("index")
    for team, cs in cs_map.items():
        tq = tq_map.get(team, {})
        team_meta[team] = {
            "rank": int(cs["constructor_rank"]),
            "total_pts": int(cs["total_points"]),
            "gp_pts": int(cs["gp_points"]),
            "sprint_pts": int(cs["sprint_points"]),
            "wins": int(cs["gp_wins"]),
            "podiums": int(cs["gp_podiums"]),
            "poles": int(cs["poles"]),
            "retirements": int(cs["retirements"]),
            "q1_slope": round(float(tq.get("q1_closed_pp10", 0.0)), 3),
            "gp_pts_slope": round(float(tq.get("gp_pts_gain_10", 0.0)), 2),
        }

    return {
        "drivers": sorted(driver_meta.keys()),
        "teams": list(cs_map.keys()),
        "teamColors": TEAM_COLORS,
        "driverMeta": driver_meta,
        "teamMeta": team_meta,
        "rows": clean_records,
        "teamRows": team_rows,
    }


def render_html_report(
    analytics: dict[str, Any],
    modeling: dict[str, Any],
    manifest_path: Path = MANIFEST_PATH,
) -> str:
    """Return the self-contained interactive HTML season report."""
    charts = {k: json.loads(fig.to_json()) for k, fig in build_all_season_figures(analytics, modeling).items()}
    explorer = _explorer_payload(analytics)
    plotly_js = plotly.offline.get_plotlyjs()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    msum = modeling["summary"]

    # Prepare clean table payloads
    constructor_tbl = _render_sortable_table(
        "tbl-constructors",
        "Official 2026 Constructors Championship Standings (click team to open Explorer)",
        [
            {"key": "constructor_rank", "label": "Pos", "type": "number", "format": "int"},
            {"key": "team", "label": "Constructor", "type": "text"},
            {"key": "total_points", "label": "Total Pts", "type": "number", "format": "int"},
            {"key": "gp_points", "label": "GP Pts", "type": "number", "format": "int"},
            {"key": "sprint_points", "label": "Sprint Pts", "type": "number", "format": "int"},
            {"key": "gp_wins", "label": "GP Wins", "type": "number", "format": "int"},
            {"key": "gp_podiums", "label": "Podiums", "type": "number", "format": "int"},
            {"key": "poles", "label": "Poles", "type": "number", "format": "int"},
            {"key": "retirements", "label": "DNFs", "type": "number", "format": "int"},
            {"key": "nonstarts", "label": "DNS", "type": "number", "format": "int"},
        ],
        analytics["constructor_standings"].to_dict("records"),
        drilldown_col="team",
        drilldown_kind="team",
    )

    driver_tbl = _render_sortable_table(
        "tbl-drivers",
        "Official 2026 Drivers Championship Standings (all 25 entrants; click driver to open Explorer)",
        [
            {"key": "championship_rank", "label": "Pos", "type": "number", "format": "int"},
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "teams_driven", "label": "Team(s)", "type": "text"},
            {"key": "total_points", "label": "Total Pts", "type": "number", "format": "int"},
            {"key": "gp_points", "label": "GP Pts", "type": "number", "format": "int"},
            {"key": "sprint_points", "label": "Sprint Pts", "type": "number", "format": "int"},
            {"key": "gp_wins", "label": "Wins", "type": "number", "format": "int"},
            {"key": "gp_podiums", "label": "Podiums", "type": "number", "format": "int"},
            {"key": "poles", "label": "Poles", "type": "number", "format": "int"},
            {"key": "starts", "label": "Starts", "type": "number", "format": "int"},
            {"key": "retirements", "label": "DNFs", "type": "number", "format": "int"},
        ],
        analytics["driver_standings"].to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    team_q1_tbl = _render_sortable_table(
        "tbl-team-q1",
        "Constructor Qualifying Pace Improvement (Theil-Sen Q1 Gap Closed per 10 Rounds)",
        [
            {"key": "rank_q1_improvement", "label": "Rank", "type": "number", "format": "int"},
            {"key": "team", "label": "Constructor", "type": "text"},
            {"key": "n_gps", "label": "GPs", "type": "number", "format": "int"},
            {"key": "q1_closed_pp10", "label": "Q1 Closed (pp/10)", "type": "number", "format": "signed3"},
            {"key": "t1_q1_gap", "label": "T1 Gap %", "type": "number", "format": "f2"},
            {"key": "t2_q1_gap", "label": "T2 Gap %", "type": "number", "format": "f2"},
            {"key": "t3_q1_gap", "label": "T3 Gap %", "type": "number", "format": "f2"},
            {"key": "qual_pos_gain_10", "label": "Qual Pos Gain/10", "type": "number", "format": "signed2"},
            {"key": "gp_pts_gain_10", "label": "GP Pts Gain/10", "type": "number", "format": "signed2"},
            {"key": "sunday_pos_gain_10", "label": "Sunday Pos Gain/10", "type": "number", "format": "signed2"},
        ],
        analytics["team_q1_improvement"].to_dict("records"),
        drilldown_col="team",
        drilldown_kind="team",
    )

    dq_rows = analytics["driver_q1_improvement"].copy()
    dq_rows["award_status"] = dq_rows.apply(
        lambda r: f"#{int(r['award_rank'])} Eligible" if r["eligible_award"] else f"Short stint (n={int(r['n_q1_valid'])})",
        axis=1,
    )
    driver_q1_tbl = _render_sortable_table(
        "tbl-driver-q1",
        "Driver Q1 Pace Improvement Across 2026 (all 25 drivers; >=15 Q1s & all 3 thirds required for award)",
        [
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "teams_driven", "label": "Team(s)", "type": "text"},
            {"key": "award_status", "label": "Award Status", "type": "text"},
            {"key": "n_q1_valid", "label": "Valid Q1s", "type": "number", "format": "int"},
            {"key": "q1_closed_pp10", "label": "Q1 Closed (pp/10)", "type": "number", "format": "signed3"},
            {"key": "t1_q1_gap", "label": "T1 Gap %", "type": "number", "format": "f2"},
            {"key": "t2_q1_gap", "label": "T2 Gap %", "type": "number", "format": "f2"},
            {"key": "t3_q1_gap", "label": "T3 Gap %", "type": "number", "format": "f2"},
            {"key": "qual_pos_gain_10", "label": "Qual Pos Gain/10", "type": "number", "format": "signed2"},
        ],
        dq_rows.to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    cons_tbl = _render_sortable_table(
        "tbl-consistency",
        "Driver Consistency Rankings (Race Classification IQR & Q1 Gap IQR; Ties Shown Explicitly)",
        [
            {"key": "race_iqr_rank_with_ties", "label": "Race Rank", "type": "number", "format": "int"},
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "teams_driven", "label": "Team(s)", "type": "text"},
            {"key": "race_pos_iqr", "label": "Race IQR", "type": "number", "format": "f2"},
            {"key": "race_pos_median", "label": "Median Finish", "type": "number", "format": "f1"},
            {"key": "n_classified", "label": "Classified", "type": "number", "format": "int"},
            {"key": "starts", "label": "Starts", "type": "number", "format": "int"},
            {"key": "n_retirements", "label": "DNFs", "type": "number", "format": "int"},
            {"key": "q1_iqr_rank_with_ties", "label": "Q1 Rank", "type": "number", "format": "int"},
            {"key": "q1_gap_iqr", "label": "Q1 IQR (pp)", "type": "number", "format": "f3"},
        ],
        analytics["driver_consistency"].to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    ground_tbl = _render_sortable_table(
        "tbl-ground",
        "Ground Made Up on Race Day (Grid Position Minus Numeric Classification; >=12 Eligible Starts)",
        [
            {"key": "gain_rank_with_ties", "label": "Rank", "type": "number", "format": "int"},
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "eligible_starts", "label": "Eligible Starts", "type": "number", "format": "int"},
            {"key": "median_grid_pos", "label": "Med Grid", "type": "number", "format": "f1"},
            {"key": "median_finish_pos", "label": "Med Finish", "type": "number", "format": "f1"},
            {"key": "median_places_gained", "label": "Med Gain", "type": "number", "format": "signed1"},
            {"key": "mean_places_gained", "label": "Mean Gain", "type": "number", "format": "signed2"},
            {"key": "starts_outside_top10", "label": "Starts >P10", "type": "number", "format": "int"},
            {"key": "outside_top10_to_top10", "label": "Top-10 Conv", "type": "number", "format": "int"},
            {"key": "pit_lane_starts", "label": "Pit-Lane Starts", "type": "number", "format": "int"},
            {"key": "nonstarts", "label": "DNS", "type": "number", "format": "int"},
            {"key": "unclassified_starts", "label": "NC Starts", "type": "number", "format": "int"},
        ],
        analytics["driver_ground_gained"].to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    loo_tbl = _render_sortable_table(
        "tbl-loo",
        "Leave-One-GP-Out (LOO) Robustness Checks Across All 23 Rounds",
        [
            {"key": "metric", "label": "Ranking Question / Metric", "type": "text"},
            {"key": "leader", "label": "Season Leader", "type": "text"},
            {"key": "leader_score", "label": "Leader Score", "type": "number", "format": "f3"},
            {"key": "runner_up", "label": "Runner-Up", "type": "text"},
            {"key": "margin_to_second", "label": "Margin", "type": "number", "format": "f3"},
            {"key": "stays_first_runs", "label": "Stays #1 (of 23)", "type": "number", "format": "int"},
            {"key": "flip_rounds", "label": "Rounds Causing Flip", "type": "text"},
        ],
        analytics["leave_one_gp_out_checks"].to_dict("records"),
    )

    tm_tbl = _render_sortable_table(
        "tbl-teammates",
        "Teammate Qualifying Trends by Pairing Stint (Separate Rows for Seat Changes)",
        [
            {"key": "team", "label": "Constructor", "type": "text"},
            {"key": "driver_a", "label": "Driver A", "type": "text"},
            {"key": "driver_b", "label": "Driver B", "type": "text"},
            {"key": "comparable_q1_rounds", "label": "Q1 Pairs (n)", "type": "number", "format": "int"},
            {"key": "gaining_driver", "label": "Gaining Driver", "type": "text"},
            {"key": "abs_turnaround_pp10", "label": "Swing (pp/10)", "type": "number", "format": "f3"},
            {"key": "qual_pos_h2h", "label": "Qual Pos H2H", "type": "text"},
            {"key": "q1_h2h", "label": "Q1 H2H", "type": "text"},
            {"key": "race_cls_h2h", "label": "Race Cls H2H", "type": "text"},
        ],
        analytics["teammate_q1_trends"].to_dict("records"),
        drilldown_col="team",
        drilldown_kind="team",
    )

    streaks_df = analytics["best_5gp_stretches"].copy()
    streaks_df["window_label"] = streaks_df.apply(
        lambda r: f"R{int(r['start_round'])}-R{int(r['end_round'])} ({r['start_grand_prix']} -> {r['end_grand_prix']})",
        axis=1,
    )
    streaks_view = pd.concat(
        [
            streaks_df[streaks_df["entity_type"] == "Constructor"].sort_values("window_5gp_points", ascending=False),
            streaks_df[streaks_df["entity_type"] == "Driver"].sort_values("window_5gp_points", ascending=False).head(12),
        ],
        ignore_index=True,
    )
    best5_tbl = _render_sortable_table(
        "tbl-best5",
        "Best Five-Consecutive-GP Scoring Windows (Grand Prix Points Only; Overlapping Windows Allowed)",
        [
            {"key": "entity_type", "label": "Type", "type": "text"},
            {"key": "entity", "label": "Entrant", "type": "text"},
            {"key": "window_label", "label": "5-GP Stretch", "type": "text"},
            {"key": "window_5gp_points", "label": "5-GP Total", "type": "number", "format": "int"},
            {"key": "window_5gp_avg", "label": "5-GP Avg", "type": "number", "format": "f2"},
            {"key": "season_gp_avg", "label": "Season Avg", "type": "number", "format": "f2"},
            {"key": "lift_vs_season_avg", "label": "Rate Lift", "type": "number", "format": "signed2"},
        ],
        streaks_view.to_dict("records"),
    )

    sunday_summary_tbl = _render_sortable_table(
        "tbl-sunday",
        "Constructor Sunday Results vs Qualifying Pace Trends (Sprint Points Listed Separately)",
        [
            {"key": "team", "label": "Constructor", "type": "text"},
            {"key": "gp_points_total", "label": "GP Points", "type": "number", "format": "int"},
            {"key": "sprint_points_total", "label": "Sprint Pts (Sep)", "type": "number", "format": "int"},
            {"key": "gp_pts_gain_10", "label": "GP Pts Slope/10", "type": "number", "format": "signed2"},
            {"key": "sunday_pos_gain_10", "label": "Med Finish Gain/10", "type": "number", "format": "signed2"},
            {"key": "q1_closed_pp10", "label": "Q1 Closed (pp/10)", "type": "number", "format": "signed3"},
        ],
        analytics["team_q1_improvement"].sort_values("gp_pts_gain_10", ascending=False).to_dict("records"),
        drilldown_col="team",
        drilldown_kind="team",
    )

    missed_tbl = _render_sortable_table(
        "tbl-missed",
        "Verified Causes for Key Top-10 Grid Starts Ending Outside Points",
        [
            {"key": "round_num", "label": "Rnd", "type": "number", "format": "int"},
            {"key": "grand_prix", "label": "Grand Prix", "type": "text"},
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "team", "label": "Team", "type": "text"},
            {"key": "grid_position_num", "label": "Grid", "type": "number", "format": "int"},
            {"key": "race_classification_raw", "label": "Finish", "type": "text"},
            {"key": "missed_outcome_type", "label": "Outcome Type", "type": "text"},
            {"key": "documented_cause", "label": "Documented Cause / Race Context", "type": "text"},
        ],
        analytics["missed_top10_opportunities"].to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    # Top individual prediction wins/misses for modeling error inspection
    preds_df = modeling["predictions"].copy()
    preds_df["abs_diff"] = preds_df["brier_improvement_form_over_grid"].abs()
    top_pred_inspect = pd.concat(
        [
            preds_df.sort_values("brier_improvement_form_over_grid", ascending=False).head(8),
            preds_df.sort_values("brier_improvement_form_over_grid", ascending=True).head(4),
        ],
        ignore_index=True,
    )
    model_inspect_tbl = _render_sortable_table(
        "tbl-model-inspect",
        "Largest Prediction Wins and Misses: Grid-Only vs Grid + 3-GP Recent Form (Rounds 9-23)",
        [
            {"key": "round_num", "label": "Rnd", "type": "number", "format": "int"},
            {"key": "grand_prix", "label": "Grand Prix", "type": "text"},
            {"key": "driver", "label": "Driver", "type": "text"},
            {"key": "grid_position_num", "label": "Grid", "type": "number", "format": "int"},
            {"key": "race_classification_raw", "label": "Finish", "type": "text"},
            {"key": "prior3_driver_top10_rate", "label": "Prior 3 T10", "type": "number", "format": "pct1"},
            {"key": "prob_top10_grid_only", "label": "P(T10) Grid", "type": "number", "format": "pct1"},
            {"key": "prob_top10_grid_plus_form", "label": "P(T10) Form", "type": "number", "format": "pct1"},
            {"key": "actual_top10", "label": "Actual", "type": "number", "format": "int"},
            {"key": "brier_improvement_form_over_grid", "label": "Brier Gain", "type": "number", "format": "signed3"},
        ],
        top_pred_inspect.to_dict("records"),
        drilldown_col="driver",
        drilldown_kind="driver",
    )

    driver_options_html = "\n".join(
        f'<option value="{escape(d)}"{" selected" if d == "George Russell" else ""}>{escape(d)}</option>'
        for d in explorer["drivers"]
    )
    compare_options_html = '<option value="AUTO" selected>Auto (Weekend Teammate)</option><option value="NONE">None</option>' + "\n".join(
        f'<option value="{escape(d)}">{escape(d)}</option>' for d in explorer["drivers"]
    )
    team_options_html = "\n".join(
        f'<option value="{escape(t)}"{" selected" if t == "Red Bull Racing" else ""}>{escape(t)}</option>'
        for t in explorer["teams"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>2026 Formula 1 Season Review</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --ok: #047857;
      --warn: #b45309;
      --danger: #b91c1c;
      --radius: 10px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.6;
    }}
    .skip-link {{
      position: absolute;
      inset-inline-start: 1rem;
      inset-block-start: -100px;
      background: var(--ink);
      color: #ffffff;
      padding: 0.6rem 1rem;
      border-radius: 6px;
      z-index: 1000;
      text-decoration: none;
      font-weight: 600;
    }}
    .skip-link:focus {{ inset-block-start: 1rem; }}
    .visually-hidden {{
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }}
    :where(a, button, select, [tabindex]):focus-visible {{
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }}
    header.hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1e3a8a 100%);
      color: #f8fafc;
      padding: 2.25rem 1.5rem 1.75rem;
      border-bottom: 4px solid #f59e0b;
    }}
    .container {{ max-width: 1240px; margin: 0 auto; padding: 0 1.25rem; }}
    .eyebrow {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #93c5fd;
      font-weight: 700;
      margin: 0 0 0.4rem;
    }}
    header.hero h1 {{
      margin: 0 0 0.5rem;
      font-size: clamp(1.75rem, 3vw, 2.5rem);
      line-height: 1.15;
    }}
    header.hero p.subtitle {{
      margin: 0;
      max-width: 78ch;
      color: #cbd5e1;
      font-size: 1rem;
    }}
    nav.section-nav {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }}
    nav.section-nav ul {{
      list-style: none;
      margin: 0;
      padding: 0.5rem 0;
      display: flex;
      gap: 0.4rem;
      overflow-x: auto;
    }}
    nav.section-nav a {{
      display: inline-flex;
      align-items: center;
      min-block-size: 36px;
      padding: 0.35rem 0.75rem;
      border-radius: 6px;
      text-decoration: none;
      color: var(--ink);
      font-size: 0.88rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    nav.section-nav a:hover {{ background: var(--surface-alt); color: var(--accent); }}
    main {{ padding: 1.75rem 0 3.5rem; }}
    section.report-section {{
      margin-block-end: 2.75rem;
      scroll-margin-top: 64px;
    }}
    section.report-section > h2 {{
      font-size: 1.55rem;
      margin: 0 0 0.4rem;
      border-bottom: 2px solid var(--border);
      padding-bottom: 0.4rem;
    }}
    .section-lead {{
      margin: 0 0 1.25rem;
      color: var(--muted);
      max-width: 82ch;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.25rem;
    }}
    .kpi-card, .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem 1.15rem;
      box-shadow: var(--shadow);
    }}
    .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }}
    .kpi-value {{ font-size: 1.45rem; font-weight: 800; margin: 0.2rem 0; color: var(--ink); }}
    .kpi-note {{ font-size: 0.84rem; color: var(--muted); }}
    .conclusions-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .conclusion-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 4px solid var(--accent);
      border-radius: var(--radius);
      padding: 1.1rem 1.2rem;
      box-shadow: var(--shadow);
    }}
    .conclusion-card h3 {{ margin: 0 0 0.45rem; font-size: 1.05rem; }}
    .conclusion-card p {{ margin: 0 0 0.55rem; font-size: 0.93rem; }}
    .caveat-pill {{
      display: inline-block;
      background: #fef3c7;
      color: #78350f;
      border: 1px solid #fcd34d;
      border-radius: 6px;
      padding: 0.25rem 0.55rem;
      font-size: 0.8rem;
      font-weight: 600;
    }}
    .finding-callout {{
      background: var(--accent-soft);
      border-left: 4px solid var(--accent);
      padding: 0.8rem 1rem;
      border-radius: 0 8px 8px 0;
      margin: 0.75rem 0 1rem;
      font-size: 0.95rem;
    }}
    .chart-box {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 0.65rem;
      margin-bottom: 1.15rem;
      box-shadow: var(--shadow);
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1rem;
      align-items: start;
    }}
    /* Tabs (Modern Web Guidance accessible tabs) */
    .tablist {{
      display: flex;
      gap: 0.25rem;
      overflow-x: auto;
      border-bottom: 1px solid var(--border);
      margin-bottom: 1rem;
    }}
    .tablist button[role="tab"],
    .tablist button {{
      position: relative;
      flex: none;
      min-block-size: 40px;
      padding: 0.55rem 0.95rem;
      border: none;
      background: transparent;
      color: var(--muted);
      font-weight: 600;
      font-size: 0.92rem;
      cursor: pointer;
    }}
    .tablist button[aria-selected="true"] {{
      color: var(--accent);
    }}
    .tablist button[aria-selected="true"]::after {{
      content: "";
      position: absolute;
      inset: auto 0 0;
      border-block-end: 3px solid var(--accent);
    }}
    .panel-inner {{ padding-top: 0.25rem; }}
    /* Responsive sortable tables */
    .table-wrapper {{
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(460px, 72vh);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--surface);
      margin-bottom: 1.15rem;
      box-shadow: var(--shadow);
    }}
    table.data-table {{
      width: 100%;
      min-inline-size: 620px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 0.87rem;
    }}
    table.data-table caption {{
      text-align: left;
      font-weight: 700;
      font-size: 0.9rem;
      padding: 0.65rem 0.9rem;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      color: var(--ink);
    }}
    table.data-table thead th {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: #f8fafc;
      border-bottom: 2px solid var(--border);
      text-align: left;
      white-space: nowrap;
      font-weight: 700;
      color: var(--ink);
    }}
    table.data-table thead th:not(:has(> button)) {{
      padding: 0.55rem 0.7rem;
    }}
    table.data-table thead th > button {{
      width: 100%;
      min-block-size: 34px;
      padding: 0.5rem 0.7rem;
      border: none;
      background: transparent;
      font: inherit;
      font-weight: 700;
      color: inherit;
      text-align: left;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
    }}
    table.data-table thead th[aria-sort="ascending"] > button::after {{ content: "▲"; font-size: 0.7rem; color: var(--accent); }}
    table.data-table thead th[aria-sort="descending"] > button::after {{ content: "▼"; font-size: 0.7rem; color: var(--accent); }}
    table.data-table tbody th,
    table.data-table tbody td {{
      padding: 0.45rem 0.7rem;
      border-bottom: 1px solid #e2e8f0;
      vertical-align: top;
    }}
    table.data-table tbody th {{
      position: sticky;
      inset-inline-start: 0;
      background: var(--surface);
      font-weight: 600;
      text-align: left;
      z-index: 1;
    }}
    table.data-table tbody tr:hover td,
    table.data-table tbody tr:hover th {{
      background: #f8fafc;
    }}
    .drill-btn {{
      border: none;
      background: transparent;
      color: var(--accent);
      font: inherit;
      font-weight: 700;
      padding: 0.15rem 0;
      min-block-size: 24px;
      cursor: pointer;
      text-decoration: underline;
      text-underline-offset: 2px;
      text-align: left;
    }}
    .explorer-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 1rem;
      align-items: end;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem;
      margin-bottom: 1rem;
    }}
    .control-group {{ display: flex; flex-direction: column; gap: 0.25rem; min-width: 190px; }}
    .control-group label {{ font-size: 0.8rem; font-weight: 700; color: var(--muted); }}
    .control-group select {{
      min-block-size: 38px;
      padding: 0.4rem 0.65rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      background: #ffffff;
    }}
    .mode-switch {{ display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }}
    .mode-switch button {{
      min-block-size: 38px;
      padding: 0.4rem 0.9rem;
      border: none;
      background: #ffffff;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }}
    .mode-switch button[aria-pressed="true"] {{
      background: var(--accent);
      color: #ffffff;
    }}
    footer.site-footer {{
      border-top: 1px solid var(--border);
      background: var(--surface);
      padding: 1.5rem 0;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    @media (max-width: 640px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <a href="#main-content" class="skip-link">Skip to main content</a>
  <div id="sort-live-status" class="visually-hidden" role="status" aria-live="polite"></div>

  <header class="hero">
    <div class="container">
      <p class="eyebrow"><a href="https://enmasantos.dev/" style="color:#5be0b6;text-decoration:none;">← enmasantos.dev</a> · 2026 Formula 1 Season Case Study</p>
      <h1 id="main-content" tabindex="-1">Who Got Faster, Who Delivered Consistently, and When Did the Championship Change?</h1>
      <p class="subtitle">
        Complete 23-Grand-Prix audit across all 506 driver-weekend records, 25 drivers, 11 constructors, and 6 Sprints (Australia through Abu Dhabi).
        Backed by DuckDB SQL, Theil-Sen trend estimation, Leave-One-GP-Out robustness checks, and chronological logistic regression backtesting.
      </p>
    </div>
  </header>

  <nav class="section-nav" aria-label="Report sections">
    <div class="container">
      <ul>
        <li><a href="#exec-summary">Executive Summary</a></li>
        <li><a href="#season-overview">Season Overview</a></li>
        <li><a href="#rankings">Season Rankings</a></li>
        <li><a href="#highlights">4 Key Highlights</a></li>
        <li><a href="#explorer">Driver &amp; Team Explorer</a></li>
        <li><a href="#modeling">Predictive Modeling</a></li>
        <li><a href="#methodology">Methodology &amp; Limits</a></li>
      </ul>
    </div>
  </nav>

  <main class="container">
    <!-- 1. EXECUTIVE SUMMARY -->
    <section id="exec-summary" class="report-section">
      <h2>Executive Summary</h2>
      <p class="section-lead">
        Three headline conclusions from the completed 2026 championship, each paired with its robustness check and qualification.
      </p>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Drivers' Champion</div>
          <div class="kpi-value">Kimi Antonelli (442)</div>
          <div class="kpi-note">411 GP + 31 Sprint pts · 10 GP wins</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Constructors' Champion</div>
          <div class="kpi-value">Mercedes (736)</div>
          <div class="kpi-note">671 GP + 65 Sprint pts · 13 GP wins</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">P3 Battle Decided By</div>
          <div class="kpi-value">1 Point (485–484)</div>
          <div class="kpi-note">Red Bull 29 vs McLaren 28 in Abu Dhabi</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Fastest Q1 Gain</div>
          <div class="kpi-value">Aston Martin (+0.44 pp/10)</div>
          <div class="kpi-note">23/23 LOO · Only 7 Sunday pts total</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Sunday Pace Surge</div>
          <div class="kpi-value">Red Bull (+9.55 pts/10)</div>
          <div class="kpi-note">23/23 LOO · 144 pts in R15–R19</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Chronological Model</div>
          <div class="kpi-value">0.1374 vs 0.1570 Brier</div>
          <div class="kpi-note">3-GP form wins 12/15 test races (-0.0196)</div>
        </div>
      </div>

      <div class="conclusions-grid">
        <article class="conclusion-card">
          <h3>1. Car Pace Gains vs. Sunday Conversion</h3>
          <p>
            <strong>Aston Martin</strong> closed the most Q1 gap to the front (<strong>+0.442 pp per 10 rounds</strong>, shrinking from 3.36% in T1 to 2.36% in T3; <strong>23/23 LOO</strong>),
            with <strong>Fernando Alonso (+0.587)</strong> and <strong>Lance Stroll (+0.489)</strong> moving in lockstep. Yet Aston Martin stayed outside the points (7 pts total, 0.00 pts/10 trend).
            On Sundays, <strong>Red Bull Racing</strong> (#2 in Q1 closure at +0.129 pp/10) led the grid at <strong>+9.55 GP pts/10 rounds</strong> (23/23 LOO).
          </p>
          <span class="caveat-pill">Qualification: Starting 3.36% off P1 meant big Q1 gains still fell short of Q3/points; Alonso-Stroll flat teammate delta (+0.004) shows car-wide progress.</span>
        </article>

        <article class="conclusion-card">
          <h3>2. How Red Bull Caught McLaren (485–484)</h3>
          <p>
            McLaren built an <strong>83-point lead</strong> by Round 13 (Italy) largely on Sprints (<strong>54 vs 20 Sprint pts, +34 edge</strong>) and early Red Bull setbacks.
            Red Bull answered with a <strong>144-point R15–R19 surge</strong> (including a +33 Azerbaijan swing when McLaren scored 0), tied McLaren in Austin (355–355) and Qatar (456–456), and clinched P3 in Abu Dhabi by 1 point, outscoring McLaren <strong>465–430 on Sundays</strong>.
          </p>
          <span class="caveat-pill">Qualification: Abu Dhabi looked decisive at +1 pt, yet the real championship hinge was R15–R19 (+93-pt Red Bull swing) after R15 Baku's McLaren zero.</span>
        </article>

        <article class="conclusion-card">
          <h3>3. Consistency &amp; Pre-Race Predictive Value</h3>
          <p>
            <strong>Nico Hulkenberg</strong> led race-finish IQR (<strong>1.50</strong>, median P11, 23/23 LOO) ahead of champion <strong>Kimi Antonelli (2.00</strong>, median P2), while <strong>Lewis Hamilton</strong> led Q1 pace IQR (<strong>0.336 pp</strong>, 21/23 LOO).
            Across Rounds 9–23, adding 3-GP prior top-10 rate and team Q1 gap beat grid-only logistic regression in <strong>12 of 15 weekends</strong> (mean Brier <strong>0.1374 vs 0.1570</strong>, -0.0196).
          </p>
          <span class="caveat-pill">Qualification: Low race IQR can mask retirements (Bottas 3.00 IQR across only 12 finishes and 11 DNFs); the model shines most when grid penalties push fast cars back (Brazil -0.1120).</span>
        </article>
      </div>

      <h3>Leave-One-GP-Out Robustness Audit</h3>
      {loo_tbl}
    </section>

    <!-- 2. SEASON OVERVIEW -->
    <section id="season-overview" class="report-section">
      <h2>Season Overview</h2>
      <p class="section-lead">
        Points by round, Grand Prix vs. Sprint separation, wins, podiums, and reliability across all 11 constructors and 25 drivers.
        Click any constructor or driver name in the tables to open their full 23-round history in the Explorer.
      </p>
      <div class="grid-2">
        <div class="chart-box"><div id="chart-constructor_cumulative"></div></div>
        <div class="chart-box"><div id="chart-constructor_split"></div></div>
      </div>
      {constructor_tbl}
      {driver_tbl}
    </section>

    <!-- 3. SEASON RANKINGS -->
    <section id="rankings" class="report-section">
      <h2>Season-Wide Rankings</h2>
      <p class="section-lead">
        Each question is answered with one chart containing round-by-round observations and a plain-English finding. Switch tabs below to inspect each ranking and its underlying leaderboard.
      </p>

      <div class="tabs" data-tabs>
        <div class="tablist" focusgroup="tablist nomemory" aria-label="Season ranking questions">
          <button type="button" id="tab-q1-team" aria-selected="true" focusgroupstart>1. Team Q1 Gain</button>
          <button type="button" id="tab-q2-drv">2. Driver Q1 Gain</button>
          <button type="button" id="tab-q3-cons">3. Consistency</button>
          <button type="button" id="tab-q4-sun">4. Sunday Improvement</button>
          <button type="button" id="tab-q5-grid">5. Ground Made Up</button>
        </div>

        <div role="tabpanel" aria-labelledby="tab-q1-team" tabindex="0">
          <div class="panel-inner">
            <div class="finding-callout">
              <strong>Finding:</strong> <strong>Aston Martin</strong> closed the most qualifying gap (<strong>+0.442 pp per 10 rounds</strong>, T1 3.36% → T3 2.36%), ahead of <strong>Red Bull Racing (+0.129 pp/10)</strong>.
              However, Aston Martin remained too far back for points (7 pts total), whereas Red Bull converted pace into <strong>+9.55 GP points per 10 rounds</strong>.
            </div>
            <div class="chart-box"><div id="chart-team_q1_trend"></div></div>
            {team_q1_tbl}
          </div>
        </div>

        <div role="tabpanel" aria-labelledby="tab-q2-drv" hidden>
          <div class="panel-inner">
            <div class="finding-callout">
              <strong>Finding:</strong> <strong>Fernando Alonso (+0.587 pp/10)</strong> and <strong>Lance Stroll (+0.489 pp/10)</strong> lead raw Q1 gap closure together in Aston Martin, signaling a car-wide gain.
              Drivers advancing both vs. the field and vs. a competitive teammate include <strong>Isack Hadjar (+0.207 field / +0.053 vs Verstappen)</strong>, <strong>George Russell (+0.030 field / +0.266 vs Antonelli)</strong>, and <strong>Lando Norris (+0.008 field / +0.103 vs Piastri)</strong>.
            </div>
            <div class="chart-box"><div id="chart-driver_vs_teammate_gain"></div></div>
            {driver_q1_tbl}
          </div>
        </div>

        <div role="tabpanel" aria-labelledby="tab-q3-cons" hidden>
          <div class="panel-inner">
            <div class="finding-callout">
              <strong>Finding:</strong> <strong>Nico Hulkenberg</strong> posted the tightest race classification IQR (<strong>1.50</strong>, median P11, 19 classified in 22 starts), just ahead of champion <strong>Kimi Antonelli (2.00</strong>, median P2, 23/23 classified).
              In one-lap pace, <strong>Lewis Hamilton</strong> was tightest (<strong>0.336 pp Q1 IQR</strong>). Notice how <strong>Valtteri Bottas</strong> shows a seemingly tidy 3.00 race IQR only because 11 DNFs leave just 12 classified finishes.
            </div>
            <div class="chart-box"><div id="chart-consistency_matrix"></div></div>
            {cons_tbl}
          </div>
        </div>

        <div role="tabpanel" aria-labelledby="tab-q4-sun" hidden>
          <div class="panel-inner">
            <div class="finding-callout">
              <strong>Finding:</strong> Excluding Sprint points so Sprint weekends carry no extra weight, <strong>Red Bull Racing</strong> improved most on Sundays (<strong>+9.55 GP pts/10 rounds</strong> and <strong>+0.625 positions/10</strong>), followed by <strong>McLaren (+6.00 GP pts/10)</strong> even though McLaren's Q1 gap slightly widened (-0.081 pp/10).
              Mercedes started strongest (185 GP pts in R1–R5) and cooled slightly (-6.15 GP pts/10) while still locking down the title.
            </div>
            <div class="chart-box"><div id="chart-team_sunday_comparison"></div></div>
            {sunday_summary_tbl}
          </div>
        </div>

        <div role="tabpanel" aria-labelledby="tab-q5-grid" hidden>
          <div class="panel-inner">
            <div class="finding-callout">
              <strong>Finding:</strong> Back-of-grid regular <strong>Sergio Perez</strong> led median race-day gain (<strong>+4.0 places</strong>, P20 → P16, 0/23 top-10 conversions), ahead of <strong>Fernando Alonso (+3.0)</strong> and <strong>Max Verstappen (+2.0</strong>, converting <strong>3 of 3</strong> outside-top-10 starts including Brazil P21→P2).
              <strong>Liam Lawson (6/9 = 66.7%)</strong> and <strong>Pierre Gasly (6/11 = 54.5%)</strong> led total outside-top-10 conversions into the points. All 14 pit-lane starts and 9 DNS entries are explicitly tracked.
            </div>
            <div class="chart-box"><div id="chart-ground_gained_bands"></div></div>
            {ground_tbl}
          </div>
        </div>
      </div>
    </section>

    <!-- 4. SEASON HIGHLIGHTS -->
    <section id="highlights" class="report-section">
      <h2>Season Highlights Investigated</h2>
      <p class="section-lead">
        Deep dives into the 485–484 constructors' finish, five-race scoring streaks, top-10 reliability losses with documented causes, and teammate turnarounds.
      </p>

      <div class="card" style="margin-bottom: 1.25rem;">
        <h3>1. The Closest Constructors' Fight: Red Bull Racing (485) vs. McLaren (484)</h3>
        <div class="finding-callout">
          <strong>Key Insight:</strong> McLaren's mid-season cushion (+83 pts after Italy R13) rested heavily on Sprints (<strong>54 vs 20 Sprint pts</strong>) and early Red Bull setbacks.
          When Red Bull unleashed its <strong>R15–R19 surge (144 GP pts)</strong> starting with Azerbaijan (+33 swing where Piastri locked up into Turn 1 run-off and Norris retired in a Turn 1 collision), Red Bull flipped an 83-point deficit into a +17 lead in Mexico, before McLaren clawed back in Vegas/Qatar to set up the 456–456 Abu Dhabi decider.
        </div>
        <div class="chart-box"><div id="chart-highlight_constructors_fight"></div></div>
      </div>

      <div class="card" style="margin-bottom: 1.25rem;">
        <h3>2. Best Sustained 5-GP Runs (GP Points Only)</h3>
        <div class="finding-callout">
          <strong>Key Insight:</strong> <strong>Mercedes (185 GP pts in R1–R5, 37.0/race)</strong> and champion <strong>Kimi Antonelli (125 GP pts in R2–R6, 25.0/race)</strong> set the early benchmark.
          <strong>Red Bull (144 pts in R15–R19, +8.58/race lift over season average)</strong> and <strong>Max Verstappen (108 pts in R15–R19, +7.64/race lift)</strong> delivered the sharpest late-season surge.
        </div>
        <div class="chart-box"><div id="chart-highlight_best_5gp"></div></div>
        {best5_tbl}
      </div>

      <div class="card" style="margin-bottom: 1.25rem;">
        <h3>3. Reliability &amp; Missed Opportunities (Top-10 Starts Finishing Outside Points)</h3>
        <div class="finding-callout">
          <strong>Key Insight:</strong> Across 230 top-10 starting slots, <strong>56 ended without GP points</strong>: 26 classified outside P10, 26 DNF retirements, and 4 DNS non-starts.
          Rookie <strong>Arvid Lindblad</strong> missed points in <strong>8 of 15</strong> top-10 starts (including a late Vegas SC spin on cold tyres, Qatar Lap 1 collision with Lawson, Abu Dhabi Lap 1 collision with Gasly, and Canada DNS).
          Title contenders lost major hauls to technical/crash woes: <strong>Piastri (6/21)</strong> via Australia/China DNS &amp; Hungary gearbox failure; <strong>Verstappen (4/20)</strong> via Monaco PU, Silverstone DRS/rear-wing failure, &amp; Zandvoort Lap 1 crash; <strong>Russell (4/22)</strong> via Canada battery, Spa L1 crash, &amp; Bahrain late PU failure.
        </div>
        <div class="chart-box"><div id="chart-highlight_missed_t10"></div></div>
        {missed_tbl}
      </div>

      <div class="card">
        <h3>4. Biggest Teammate Turnaround &amp; Seat Changes</h3>
        <div class="finding-callout">
          <strong>Key Insight:</strong> In Q1 pace, <strong>George Russell</strong> delivered the largest intra-team turnaround (<strong>+0.266 pp/10 rounds</strong> vs. <strong>Kimi Antonelli</strong>, flipping from +0.225% slower in T1 to -0.214% faster in T3 and winning 9 of the last 12 Q1 duels).
          Yet Antonelli still won final qualifying head-to-head (<strong>13–10</strong>) and Sunday classifications (<strong>15–6</strong>). Seat changes are plotted separately: <strong>Isack Hadjar</strong> missed R12–14 with a wrist fracture (<strong>Liam Lawson</strong> promoted to Red Bull, <strong>Yuki Tsunoda</strong> subbed at Racing Bulls), and Haas replaced <strong>Esteban Ocon</strong> after R18 with <strong>Ryo Hirakawa (R19)</strong> and <strong>Rafael Camara (R20–23)</strong>.
        </div>
        <div class="chart-box"><div id="chart-highlight_teammate_turnaround"></div></div>
        {tm_tbl}
      </div>
    </section>

    <!-- 5. DRIVER & TEAM EXPLORER -->
    <section id="explorer" class="report-section">
      <h2>Interactive Driver &amp; Team Explorer</h2>
      <p class="section-lead">
        Inspect every round, compare teammates or rivals on the same Q1 &amp; race timeline, and verify sample sizes and non-finishes.
      </p>

      <div class="explorer-controls">
        <div class="control-group">
          <span style="font-size:0.8rem;font-weight:700;color:var(--muted);">Explorer Mode</span>
          <div class="mode-switch" role="group" aria-label="Explorer mode">
            <button type="button" id="btn-mode-driver" aria-pressed="true">Driver</button>
            <button type="button" id="btn-mode-team" aria-pressed="false">Constructor</button>
          </div>
        </div>
        <div class="control-group" id="wrap-driver-select">
          <label for="explorer-driver">Primary Driver (25)</label>
          <select id="explorer-driver">{driver_options_html}</select>
        </div>
        <div class="control-group" id="wrap-compare-select">
          <label for="explorer-compare">Compare Against</label>
          <select id="explorer-compare">{compare_options_html}</select>
        </div>
        <div class="control-group" id="wrap-team-select" hidden>
          <label for="explorer-team">Constructor (11)</label>
          <select id="explorer-team">{team_options_html}</select>
        </div>
      </div>

      <div id="explorer-kpis" class="kpi-grid"></div>
      <div class="chart-box"><div id="chart-explorer"></div></div>
      <div tabindex="0" role="region" aria-labelledby="explorer-table-caption" class="table-wrapper">
        <table id="tbl-explorer" class="data-table">
          <caption id="explorer-table-caption">Round-by-Round Timeline for Selected Entrant</caption>
          <thead id="explorer-thead"></thead>
          <tbody id="explorer-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- 6. MODELING PANEL -->
    <section id="modeling" class="report-section">
      <h2>Predicting a Top-Ten Finish</h2>
      <p class="section-lead">
        Chronological expanding-window test across Rounds 9–23 (330 driver-starts, initial training on Rounds 1–8): does adding the preceding 3 GPs' driver top-10 rate and team Q1 pace gap improve top-10 probability forecasts once the grid is known?
      </p>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Grid-Only Baseline Brier</div>
          <div class="kpi-value">{msum["mean_brier_grid_only"]:.4f}</div>
          <div class="kpi-note">Mean across 15 test weekends</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Grid + 3-GP Form Brier</div>
          <div class="kpi-value">{msum["mean_brier_grid_plus_form"]:.4f}</div>
          <div class="kpi-note">Strict pre-race features &amp; scaler</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Overall Improvement</div>
          <div class="kpi-value">{msum["overall_diff_form_minus_grid"]:+.4f}</div>
          <div class="kpi-note">Form beat baseline in {msum["weekends_form_improved"]}/15 GPs</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Biggest Form Win</div>
          <div class="kpi-value">R20 Brazil ({msum["best_form_weekend"]["brier_diff_form_minus_grid"]:+.4f})</div>
          <div class="kpi-note">Caught Verstappen P21 &amp; Hamilton P20 recovery</div>
        </div>
      </div>

      <div class="finding-callout">
        <strong>Model Interpretation:</strong> Adding 3-GP recent form beats the grid-only baseline in <strong>12 of 15</strong> races, cutting Brier error most dramatically when grid penalties misstate car pace: in <strong>Brazil (R20)</strong>, PU penalties dropped Verstappen to P21 and Hamilton to P20; grid-only predicted 7.8% and 9.6% top-10 odds while the form model gave 37.1% and 46.4% as both surged into the points.
        Conversely, in <strong>Netherlands (R12)</strong>, recent form slightly hurt (+0.0240) because high confidence in Verstappen (P7 grid, 100% prior form) suffered a full penalty when he crashed on Lap 1.
      </div>

      <div class="chart-box"><div id="chart-modeling_brier"></div></div>
      {model_inspect_tbl}
    </section>

    <!-- 7. METHODOLOGY & LIMITATIONS -->
    <section id="methodology" class="report-section">
      <h2>Methodology, Reproducibility &amp; Limitations</h2>
      <div class="grid-2">
        <div class="card">
          <h3>Metric Definitions &amp; Pre-Registered Thresholds</h3>
          <ul>
            <li><strong>Q1 Pace Gap:</strong> <code>100 × (driver Q1 s ÷ fastest valid Q1 s − 1)</code> across the full field. Team gap averages valid Q1 cars in the round (sensitivity check with strictly both cars yields identical #1/#2).</li>
            <li><strong>Theil–Sen Trend:</strong> Median pairwise slope across eligible rounds, scaled per 10 rounds so single-session outliers (e.g., Oliver Bearman's 14.09% Las Vegas Q1 lap) do not skew full-season rates.</li>
            <li><strong>Eligibility Thresholds (set pre-analysis):</strong> Improvement awards &amp; headline teammate trends require ≥15 comparable rounds with ≥1 in each calendar third (R1–8, R9–16, R17–23). Consistency &amp; ground-gained require ≥12 eligible rows; ties are displayed via SQL <code>RANK()</code>.</li>
            <li><strong>Race Classification vs. Checkered Flag:</strong> 10 entries carry a numeric position alongside <code>DNF</code> (e.g., Barcelona Leclerc P15 DNF). Separate SQL flags distinguish <code>is_classified</code>, <code>took_flag</code>, <code>is_retirement</code>, and <code>is_dns</code>.</li>
          </ul>
        </div>
        <div class="card">
          <h3>Limitations &amp; Provenance</h3>
          <ul>
            <li><strong>Qualifying &amp; Race Confounders:</strong> Q1 gaps do not adjust for fuel load, track evolution, wet/mixed timing windows, or traffic; race-day gains depend heavily on starting band and pit-lane/grid penalties.</li>
            <li><strong>Strategy Data Scope:</strong> Pit-stop counts and tyre stint durations (optional OpenF1 extension) are excluded from the core pipeline, leaving strategy confounding uncontrolled.</li>
            <li><strong>Modeling Sample Size:</strong> The chronological backtest covers 15 weekends (330 starts) and uses logistic regression without explicit reliability/weather covariates.</li>
            <li><strong>Reproducibility:</strong> Built from <code>F1_2026_Driver_Weekend_Data.csv</code> (506 rows, SHA-256 <code>{escape(str(manifest.get("inputs", {}).get("raw_csv", {}).get("sha256", ""))[:16])}…</code>), verified at 0 diffs against Formula1.com official pages and FastF1 schedule.</li>
          </ul>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="container">
      2026 Formula 1 Season Review · Generated via Python, DuckDB SQL, scikit-learn, and Plotly · Enmanuel De los Santos Cruz (2026).
    </div>
  </footer>

  <script>{plotly_js}</script>
  <script>
    const CHARTS = {json.dumps(charts)};
    const EXPLORER = {json.dumps(explorer)};

    function renderAllStaticCharts() {{
      for (const [key, fig] of Object.entries(CHARTS)) {{
        const el = document.getElementById("chart-" + key);
        if (el) {{
          Plotly.newPlot(el, fig.data, fig.layout, {{responsive: true, displaylogo: false}});
        }}
      }}
    }}

    // Accessible Tabs with Modern Web Guidance (hidden="until-found", beforematch, focusgroup fallback)
    function initTabs() {{
      document.querySelectorAll("[data-tabs]").forEach((root) => {{
        const tablist = root.querySelector(".tablist");
        const tabs = [...tablist.querySelectorAll("button")];
        const panels = [...root.querySelectorAll('[role="tabpanel"]')];

        function selectTab(targetTab, focusTab = false) {{
          const targetId = targetTab.id;
          tabs.forEach((tab) => {{
            const selected = tab === targetTab;
            tab.setAttribute("aria-selected", String(selected));
            tab.toggleAttribute("focusgroupstart", selected);
          }});
          panels.forEach((panel) => {{
            const active = panel.getAttribute("aria-labelledby") === targetId;
            if (active) {{
              panel.removeAttribute("hidden");
              panel.setAttribute("tabindex", "0");
              requestAnimationFrame(() => {{
                panel.querySelectorAll(".js-plotly-plot").forEach((plt) => Plotly.Plots.resize(plt));
              }});
            }} else {{
              panel.setAttribute("hidden", "until-found");
              panel.removeAttribute("tabindex");
            }}
          }});
          targetTab.scrollIntoView({{ block: "nearest", inline: "nearest" }});
          if (focusTab) targetTab.focus();
        }}

        // Set initial until-found state on hidden panels
        panels.forEach((p, idx) => {{
          if (idx > 0) p.setAttribute("hidden", "until-found");
        }});

        tabs.forEach((tab, idx) => {{
          tab.addEventListener("click", () => selectTab(tab));
          tab.addEventListener("keydown", (e) => {{
            if (e.key === "ArrowRight") {{
              e.preventDefault();
              selectTab(tabs[(idx + 1) % tabs.length], true);
            }} else if (e.key === "ArrowLeft") {{
              e.preventDefault();
              selectTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
            }} else if (e.key === "Home") {{
              e.preventDefault();
              selectTab(tabs[0], true);
            }} else if (e.key === "End") {{
              e.preventDefault();
              selectTab(tabs[tabs.length - 1], true);
            }}
          }});
        }});

        panels.forEach((panel) => {{
          panel.addEventListener("beforematch", () => {{
            const tab = tabs.find((t) => t.id === panel.getAttribute("aria-labelledby"));
            if (tab) selectTab(tab);
          }});
        }});
      }});
    }}

    // Accessible Sortable Tables (Invoker Commands + click fallback + moveBefore fallback)
    function initSortableTables() {{
      const collator = new Intl.Collator(undefined, {{ numeric: true, sensitivity: "base" }});
      const liveStatus = document.getElementById("sort-live-status");

      document.querySelectorAll("table.data-table").forEach((table) => {{
        const tbody = table.tBodies[0];
        if (!tbody || !table.tHead) return;

        function sortBy(button) {{
          const th = button.closest("th");
          const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
          for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
          th.setAttribute("aria-sort", dir);

          const colIdx = th.cellIndex;
          const dtype = th.dataset.type || "text";
          const factor = dir === "ascending" ? 1 : -1;
          const rows = [...tbody.rows];
          rows.sort((a, b) => {{
            const va = a.cells[colIdx]?.dataset.value ?? a.cells[colIdx]?.textContent.trim() ?? "";
            const vb = b.cells[colIdx]?.dataset.value ?? b.cells[colIdx]?.textContent.trim() ?? "";
            if (dtype === "number") {{
              const na = va === "" ? Number.POSITIVE_INFINITY : Number(va);
              const nb = vb === "" ? Number.POSITIVE_INFINITY : Number(vb);
              return factor * (na - nb);
            }}
            return factor * collator.compare(va, vb);
          }});
          for (const row of rows) {{
            if (typeof tbody.moveBefore === "function") {{
              tbody.moveBefore(row, null);
            }} else {{
              tbody.appendChild(row);
            }}
          }}
          if (liveStatus) {{
            liveStatus.textContent = `Sorted by ${{button.textContent.trim()}}, ${{dir}}, ${{rows.length}} rows`;
          }}
        }}

        table.addEventListener("command", (event) => {{
          if (event.command === "--sort") sortBy(event.source);
        }});
        if (!("commandForElement" in HTMLButtonElement.prototype)) {{
          table.tHead.querySelectorAll('button[command="--sort"]').forEach((btn) => {{
            btn.addEventListener("click", () => sortBy(btn));
          }});
        }}
      }});
    }}

    // Interactive Driver & Team Explorer
    function initExplorer() {{
      const btnDriver = document.getElementById("btn-mode-driver");
      const btnTeam = document.getElementById("btn-mode-team");
      const wrapDrv = document.getElementById("wrap-driver-select");
      const wrapCmp = document.getElementById("wrap-compare-select");
      const wrapTm = document.getElementById("wrap-team-select");
      const selDrv = document.getElementById("explorer-driver");
      const selCmp = document.getElementById("explorer-compare");
      const selTm = document.getElementById("explorer-team");
      const kpisEl = document.getElementById("explorer-kpis");
      const theadEl = document.getElementById("explorer-thead");
      const tbodyEl = document.getElementById("explorer-tbody");
      const chartEl = document.getElementById("chart-explorer");

      let mode = "driver";

      function setMode(newMode) {{
        mode = newMode;
        btnDriver.setAttribute("aria-pressed", String(mode === "driver"));
        btnTeam.setAttribute("aria-pressed", String(mode === "team"));
        wrapDrv.hidden = mode !== "driver";
        wrapCmp.hidden = mode !== "driver";
        wrapTm.hidden = mode !== "team";
        renderExplorer();
      }}

      function renderDriverExplorer() {{
        const drv = selDrv.value;
        const cmpMode = selCmp.value;
        const meta = EXPLORER.driverMeta[drv];
        const rows = EXPLORER.rows.filter((r) => r.driver === drv);
        const cmpRows = rows.map((r) => {{
          if (cmpMode === "NONE") return null;
          if (cmpMode === "AUTO") {{
            return EXPLORER.rows.find((x) => x.round === r.round && x.team === r.team && x.driver !== drv) || null;
          }}
          return EXPLORER.rows.find((x) => x.round === r.round && x.driver === cmpMode) || null;
        }});

        kpisEl.innerHTML = `
          <div class="kpi-card"><div class="kpi-label">Championship</div><div class="kpi-value">P${{meta.rank}} · ${{meta.total_pts}} pts</div><div class="kpi-note">GP ${{meta.gp_pts}} + Sprint ${{meta.sprint_pts}} · ${{meta.teams}}</div></div>
          <div class="kpi-card"><div class="kpi-label">Q1 Trend (pp/10)</div><div class="kpi-value">${{meta.q1_slope !== null ? (meta.q1_slope >= 0 ? "+" : "") + meta.q1_slope.toFixed(3) : "—"}}</div><div class="kpi-note">Valid Q1s: n=${{meta.q1_n}} (${{meta.eligible_q1 ? "Award eligible" : "Short stint"}})</div></div>
          <div class="kpi-card"><div class="kpi-label">Consistency (IQR)</div><div class="kpi-value">Race ${{meta.race_iqr ?? "—"}} · Q1 ${{meta.q1_iqr ?? "—"}}</div><div class="kpi-note">${{meta.classified}} classified in ${{meta.starts}} starts</div></div>
          <div class="kpi-card"><div class="kpi-label">Wins / Podiums / Non-Finishes</div><div class="kpi-value">${{meta.wins}}W · ${{meta.podiums}}P · ${{meta.dnfs}} DNF</div><div class="kpi-note">DNS: ${{meta.dns}}</div></div>
        `;

        const latestTeam = rows[rows.length - 1]?.team || "";
        const col = EXPLORER.teamColors[latestTeam] || "#1d4ed8";
        const dnfRows = rows.filter((r) => r.is_dnf || r.is_dns);
        const traces = [
          {{
            x: rows.map((r) => r.round),
            y: rows.map((r) => r.q1_gap),
            mode: "lines+markers",
            name: `${{drv}} Q1 Gap %`,
            line: {{ color: col, width: 2.5 }},
            marker: {{ size: 7 }},
            xaxis: "x",
            yaxis: "y",
          }},
          {{
            x: rows.map((r) => r.round),
            y: rows.map((r) => r.grid),
            mode: "lines+markers",
            name: "Grid Pos (♦ = Pit Lane)",
            line: {{ color: "#94a3b8", dash: "dot", width: 1.8 }},
            marker: {{ size: 7, symbol: rows.map((r) => r.pit_lane ? "diamond" : "circle") }},
            xaxis: "x2",
            yaxis: "y2",
          }},
          {{
            x: rows.map((r) => r.round),
            y: rows.map((r) => r.race_num),
            mode: "lines+markers",
            name: "Classified Finish",
            line: {{ color: col, width: 2.5 }},
            marker: {{ size: 7 }},
            xaxis: "x2",
            yaxis: "y2",
          }},
          {{
            x: dnfRows.map((r) => r.round),
            y: dnfRows.map((r) => r.race_num ?? 21.5),
            mode: "markers",
            name: "DNF / DNS",
            marker: {{ color: "#dc2626", size: 10, symbol: "x" }},
            text: dnfRows.map((r) => `${{r.gp}}: ${{r.status}} (P${{r.race_raw}})`),
            hovertemplate: "%{{text}}<extra></extra>",
            xaxis: "x2",
            yaxis: "y2",
          }},
          {{
            x: rows.map((r) => r.round),
            y: rows.map((r) => r.gp_pts),
            type: "bar",
            name: "GP Pts",
            marker: {{ color: col, opacity: 0.8 }},
            xaxis: "x3",
            yaxis: "y3",
          }},
          {{
            x: rows.map((r) => r.round),
            y: rows.map((r) => r.sprint_pts ?? 0),
            type: "bar",
            name: "Sprint Pts",
            marker: {{ color: "#f59e0b" }},
            xaxis: "x3",
            yaxis: "y3",
          }},
        ];
        if (cmpMode !== "NONE") {{
          const label = cmpMode === "AUTO" ? "Teammate Q1 Gap %" : `${{cmpMode}} Q1 Gap %`;
          traces.push({{
            x: rows.map((r) => r.round),
            y: cmpRows.map((c) => (c ? c.q1_gap : null)),
            mode: "lines+markers",
            name: label,
            line: {{ color: "#f59e0b", width: 2, dash: "dash" }},
            marker: {{ size: 5 }},
            xaxis: "x",
            yaxis: "y",
          }});
        }}

        const layout = {{
          title: {{ text: `${{drv}} — Full 2026 Weekend Timeline`, x: 0.01 }},
          height: 620,
          barmode: "stack",
          grid: {{ rows: 3, columns: 1, pattern: "independent", roworder: "top to bottom" }},
          paper_bgcolor: "#ffffff",
          plot_bgcolor: "#f8fafc",
          margin: {{ l: 56, r: 24, t: 54, b: 44 }},
          xaxis: {{ title: "", dtick: 1 }},
          yaxis: {{ title: "Q1 % Gap", gridcolor: "#e2e8f0" }},
          xaxis2: {{ title: "", dtick: 1 }},
          yaxis2: {{ title: "Position (1 = Top)", autorange: "reversed", dtick: 5, gridcolor: "#e2e8f0" }},
          xaxis3: {{ title: "Round", dtick: 1 }},
          yaxis3: {{ title: "Weekend Pts", gridcolor: "#e2e8f0" }},
          legend: {{ orientation: "h", y: 1.05, x: 1, xanchor: "right" }},
        }};
        Plotly.newPlot(chartEl, traces, layout, {{ responsive: true, displaylogo: false }});

        theadEl.innerHTML = "<tr><th scope='col'>Rnd</th><th scope='col'>Grand Prix</th><th scope='col'>Team</th><th scope='col'>Qual</th><th scope='col'>Q1 Gap</th><th scope='col'>Grid</th><th scope='col'>Finish</th><th scope='col'>Status</th><th scope='col'>GP Pts</th><th scope='col'>Sprint</th><th scope='col'>Vs Compare</th></tr>";
        tbodyEl.innerHTML = rows.map((r, i) => {{
          const c = cmpRows[i];
          const cStr = c ? `${{c.code}}: Q1 ${{c.q1_gap !== null ? c.q1_gap.toFixed(2) + "%" : "—"}} / P${{c.race_raw}}` : "—";
          const gridBadge = r.pit_lane ? `${{r.grid}} (Pit)` : `${{r.grid}}`;
          const spStr = r.sprint_pts !== null ? `${{r.sprint_pts}} (P${{r.sprint_raw}})` : "—";
          return `<tr><th scope='row'>${{r.round}}</th><td>${{r.gp}}</td><td>${{r.team}}</td><td>${{r.qual_raw}}</td><td>${{r.q1_gap !== null ? r.q1_gap.toFixed(2) + "%" : "—"}}</td><td>${{gridBadge}}</td><td>${{r.race_raw}}</td><td>${{r.status}}</td><td>${{r.gp_pts}}</td><td>${{spStr}}</td><td>${{cStr}}</td></tr>`;
        }}).join("");
      }}

      function renderTeamExplorer() {{
        const team = selTm.value;
        const meta = EXPLORER.teamMeta[team];
        const tRows = EXPLORER.teamRows.filter((r) => r.team === team);
        const dRows = EXPLORER.rows.filter((r) => r.team === team);
        const col = EXPLORER.teamColors[team] || "#1d4ed8";

        kpisEl.innerHTML = `
          <div class="kpi-card"><div class="kpi-label">Constructor Rank</div><div class="kpi-value">P${{meta.rank}} · ${{meta.total_pts}} pts</div><div class="kpi-note">GP ${{meta.gp_pts}} + Sprint ${{meta.sprint_pts}}</div></div>
          <div class="kpi-card"><div class="kpi-label">Q1 Pace Slope</div><div class="kpi-value">${{meta.q1_slope >= 0 ? "+" : ""}}${{meta.q1_slope.toFixed(3)}} pp/10</div><div class="kpi-note">GP pts trend: ${{meta.gp_pts_slope >= 0 ? "+" : ""}}${{meta.gp_pts_slope.toFixed(2)}}/10</div></div>
          <div class="kpi-card"><div class="kpi-label">Poles / Wins / Podiums</div><div class="kpi-value">${{meta.poles}} · ${{meta.wins}} · ${{meta.podiums}}</div><div class="kpi-note">DNFs across both cars: ${{meta.retirements}}</div></div>
        `;

        const traces = [
          {{
            x: tRows.map((r) => r.round),
            y: tRows.map((r) => r.q1_gap),
            mode: "lines+markers",
            name: "Team Avg Q1 Gap %",
            line: {{ color: col, width: 2.5 }},
            xaxis: "x",
            yaxis: "y",
          }},
          {{
            x: tRows.map((r) => r.round),
            y: tRows.map((r) => r.gp_pts),
            type: "bar",
            name: "GP Points",
            marker: {{ color: col, opacity: 0.75 }},
            xaxis: "x2",
            yaxis: "y2",
          }},
          {{
            x: tRows.map((r) => r.round),
            y: tRows.map((r) => r.trail5_pts),
            mode: "lines",
            name: "Trailing 5-GP Mean",
            line: {{ color: "#0f172a", width: 2.2 }},
            xaxis: "x2",
            yaxis: "y2",
          }},
        ];
        Plotly.newPlot(chartEl, traces, {{
          title: {{ text: `${{team}} — Qualifying Pace & Sunday Scoring Trajectory`, x: 0.01 }},
          height: 490,
          grid: {{ rows: 2, columns: 1, pattern: "independent", roworder: "top to bottom" }},
          paper_bgcolor: "#ffffff",
          plot_bgcolor: "#f8fafc",
          margin: {{ l: 56, r: 24, t: 54, b: 44 }},
          xaxis: {{ dtick: 1 }},
          yaxis: {{ title: "Team Q1 % Gap", gridcolor: "#e2e8f0" }},
          xaxis2: {{ title: "Round", dtick: 1 }},
          yaxis2: {{ title: "GP Points", gridcolor: "#e2e8f0" }},
          legend: {{ orientation: "h", y: 1.06, x: 1, xanchor: "right" }},
        }}, {{ responsive: true, displaylogo: false }});

        theadEl.innerHTML = "<tr><th scope='col'>Rnd</th><th scope='col'>Grand Prix</th><th scope='col'>Team Q1 Gap</th><th scope='col'>GP Pts</th><th scope='col'>Sprint Pts</th><th scope='col'>Trail 5-GP Mean</th><th scope='col'>Car Results</th></tr>";
        tbodyEl.innerHTML = tRows.map((r) => {{
          const cars = dRows.filter((d) => d.round === r.round).map((d) => `${{d.code}} (G${{d.grid}}→P${{d.race_raw}}, ${{d.status}})`).join(" | ");
          return `<tr><th scope='row'>${{r.round}}</th><td>${{r.gp}}</td><td>${{r.q1_gap !== null ? r.q1_gap.toFixed(2) + "%" : "—"}}</td><td>${{r.gp_pts}}</td><td>${{r.sprint_pts}}</td><td>${{r.trail5_pts ?? "—"}}</td><td>${{cars}}</td></tr>`;
        }}).join("");
      }}

      function renderExplorer() {{
        if (mode === "driver") renderDriverExplorer();
        else renderTeamExplorer();
      }}

      btnDriver.addEventListener("click", () => setMode("driver"));
      btnTeam.addEventListener("click", () => setMode("team"));
      selDrv.addEventListener("change", renderExplorer);
      selCmp.addEventListener("change", renderExplorer);
      selTm.addEventListener("change", renderExplorer);

      // Wire all drilldown buttons from leaderboards
      document.body.addEventListener("click", (e) => {{
        const btn = e.target.closest(".drill-btn");
        if (!btn) return;
        const kind = btn.dataset.kind;
        const entity = btn.dataset.entity;
        if (kind === "driver") {{
          selDrv.value = entity;
          setMode("driver");
        }} else if (kind === "team") {{
          selTm.value = entity;
          setMode("team");
        }}
        document.getElementById("explorer").scrollIntoView({{ behavior: "smooth" }});
      }});

      renderExplorer();
    }}

    document.addEventListener("DOMContentLoaded", () => {{
      renderAllStaticCharts();
      initTabs();
      initSortableTables();
      initExplorer();
    }});
  </script>
</body>
</html>
"""
    return html


def generate_html_report(
    analytics: dict[str, Any],
    modeling: dict[str, Any],
    out_path: Path = REPORT_HTML_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> Path:
    """Write the self-contained season report for local use."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(analytics, modeling, manifest_path), encoding="utf-8")
    return out_path
