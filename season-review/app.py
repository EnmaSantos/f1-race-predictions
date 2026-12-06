"""Streamlit web application for the 2026 Formula 1 Season Review."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

SEASON_REVIEW_DIR = Path(__file__).resolve().parent
if str(SEASON_REVIEW_DIR) not in sys.path:
    sys.path.insert(0, str(SEASON_REVIEW_DIR))

from src.analytics import run_analytics
from src.charts import (
    build_all_season_figures,
    build_driver_explorer_figure,
    build_team_explorer_figure,
)
from src.config import (
    DUCKDB_PATH,
    MANIFEST_PATH,
    RAW_CSV_PATH,
    REPORT_HTML_PATH,
    SQL_DIR,
)
from src.ingest import run_ingestion
from src.modeling import run_modeling_backtest

st.set_page_config(
    page_title="2026 Formula 1 Season Review | NYTKM Portfolio",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #f8fafc; }
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1260px; }
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
      }
      .finding-box {
        background: #eff6ff;
        border-left: 4px solid #1d4ed8;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0 1rem;
        color: #0f172a;
      }
      .caveat-box {
        background: #fef3c7;
        border-left: 4px solid #d97706;
        padding: 0.55rem 0.9rem;
        border-radius: 0 8px 8px 0;
        margin: 0.35rem 0 0.9rem;
        font-size: 0.9rem;
        color: #78350f;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading 2026 F1 season database and models...")
def load_season_bundle():
    """Load validated DuckDB analytics, modeling backtest, and shared Plotly figures."""
    if not DUCKDB_PATH.exists():
        run_ingestion()
    analytics = run_analytics()
    modeling = run_modeling_backtest()
    figures = build_all_season_figures(analytics, modeling)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    return analytics, modeling, figures, manifest


analytics, modeling, figures, manifest = load_season_bundle()
msum = modeling["summary"]

with st.sidebar:
    st.title("2026 F1 Season Review")
    st.caption("Australia → Abu Dhabi · 23 GPs · 6 Sprints · 506 Driver-Weekends")
    page = st.radio(
        "Navigate",
        [
            "Executive Summary",
            "Season Overview",
            "Season-Wide Rankings",
            "4 Key Highlights",
            "Driver & Team Explorer",
            "NYTKM Modeling Backtest",
            "Methodology & SQL",
        ],
        index=0,
    )
    st.divider()
    st.markdown("**Verification**")
    st.caption(
        f"DuckDB checks: {'Passed' if manifest.get('validation_passed', True) else 'Check'}\n\n"
        f"CSV SHA-256: `{str(manifest.get('inputs', {}).get('raw_csv', {}).get('sha256', ''))[:12]}…`"
    )
    if REPORT_HTML_PATH.exists():
        st.download_button(
            "Download HTML Report",
            data=REPORT_HTML_PATH.read_bytes(),
            file_name="f1_2026_season_review.html",
            mime="text/html",
            width="stretch",
        )
    if RAW_CSV_PATH.exists():
        st.download_button(
            "Download Season CSV",
            data=RAW_CSV_PATH.read_bytes(),
            file_name="F1_2026_Driver_Weekend_Data.csv",
            mime="text/csv",
            width="stretch",
        )

st.title("2026 Formula 1 Season Review")
st.caption("Who got faster, who delivered consistently, and when did the championship change?")

if page == "Executive Summary":
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Drivers' Champion", "Kimi Antonelli", "442 pts · 10 wins")
    c2.metric("Constructors' Champion", "Mercedes", "736 pts · 13 wins")
    c3.metric("P3 Decided By", "1 Point", "Red Bull 485–484")
    c4.metric("Top Q1 Closure", "Aston Martin", "+0.442 pp/10 (23/23)")
    c5.metric("Top Sunday Surge", "Red Bull Racing", "+9.55 pts/10 (23/23)")
    c6.metric("Model Brier Score", f"{msum['mean_brier_grid_plus_form']:.4f}", f"{msum['overall_diff_form_minus_grid']:+.4f} vs Grid")

    st.subheader("Three Headline Conclusions")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 1. Car Pace Gains vs. Sunday Conversion")
        st.write(
            "**Aston Martin** closed the largest Q1 gap (**+0.442 pp per 10 rounds**, T1 3.36% → T3 2.36%; **23/23 LOO**), "
            "with **Alonso (+0.587)** and **Stroll (+0.489)** improving together. Yet they scored only **7 points** total "
            "because they started >3.3% off P1. On Sundays, **Red Bull Racing** led at **+9.55 GP pts/10** (23/23 LOO)."
        )
        st.markdown(
            "<div class='caveat-box'>Qualification: Flat Alonso–Stroll delta (+0.004 pp/10) shows car-wide gain rather than individual driver leap.</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown("#### 2. How Red Bull Caught McLaren (485–484)")
        st.write(
            "McLaren built an **83-point lead** through Round 13 (Italy) backed by a **+34 Sprint advantage** (`54` vs. `20`). "
            "Red Bull answered with a **144-point R15–R19 surge** (kicked off by `+33` in Azerbaijan where McLaren scored `0`), "
            "tied in Austin and Qatar, and clinched P3 by 1 point in Abu Dhabi (`465–430` on Sundays)."
        )
        st.markdown(
            "<div class='caveat-box'>Qualification: Abu Dhabi (+1) sealed the result, but the R15–R19 swing (+93 pts) turned the battle.</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown("#### 3. Consistency & Pre-Race Form Modeling")
        st.write(
            "**Nico Hulkenberg** led race-classification IQR (**1.50**, median P11, **23/23 LOO**) ahead of **Antonelli (2.00)**, "
            "while **Lewis Hamilton** led Q1 pace IQR (**0.336 pp**, **21/23 LOO**). In chronological backtesting across Rounds 9–23, "
            "adding 3-GP form cut Brier error from **0.1570 to 0.1374** (**12/15 races improved**)."
        )
        st.markdown(
            "<div class='caveat-box'>Qualification: Bottas (3.00 IQR) shows low IQR can mask 11 DNFs across 22 starts; form gains peak on grid-penalty weekends (Brazil -0.1120).</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Leave-One-GP-Out Robustness Audit (All 23 Rounds)")
    st.dataframe(analytics["leave_one_gp_out_checks"], width="stretch", hide_index=True)

elif page == "Season Overview":
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(figures["constructor_cumulative"], width="stretch", theme=None)
    with col_b:
        st.plotly_chart(figures["constructor_split"], width="stretch", theme=None)

    st.subheader("Official 2026 Constructors' Standings")
    st.dataframe(analytics["constructor_standings"], width="stretch", hide_index=True)

    st.subheader("Official 2026 Drivers' Standings (All 25 Entrants)")
    st.dataframe(analytics["driver_standings"], width="stretch", hide_index=True)

elif page == "Season-Wide Rankings":
    t1, t2, t3, t4, t5 = st.tabs(
        [
            "1. Team Q1 Gain",
            "2. Driver Q1 Gain",
            "3. Consistency",
            "4. Sunday Improvement",
            "5. Ground Made Up",
        ]
    )
    with t1:
        st.markdown(
            "<div class='finding-box'><strong>Finding:</strong> Aston Martin closed the largest Q1 gap (+0.442 pp/10 rounds, T1 3.36% → T3 2.36%), "
            "yet gained 0.00 GP pts/10 because they started >3.3% behind. Red Bull (#2 Q1 closure at +0.129 pp/10) led Sunday conversion (+9.55 GP pts/10).</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["team_q1_trend"], width="stretch", theme=None)
        st.dataframe(analytics["team_q1_improvement"], width="stretch", hide_index=True)

    with t2:
        st.markdown(
            "<div class='finding-box'><strong>Finding:</strong> Alonso (+0.587 pp/10) and Stroll (+0.489 pp/10) move together in Aston Martin (car-wide gain). "
            "Drivers advancing both against the field and a competitive teammate include Hadjar (+0.207 / +0.053 vs Verstappen), Russell (+0.030 / +0.266 vs Antonelli), and Norris (+0.008 / +0.103 vs Piastri).</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["driver_vs_teammate_gain"], width="stretch", theme=None)
        st.dataframe(analytics["driver_q1_improvement"], width="stretch", hide_index=True)

    with t3:
        st.markdown(
            "<div class='finding-box'><strong>Finding:</strong> Hulkenberg posted the tightest race IQR (1.50, median P11, 19 classified / 22 starts), edging champion Antonelli (2.00, median P2). "
            "Hamilton led one-lap Q1 consistency (0.336 pp IQR). Ties are shown explicitly via SQL RANK().</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["consistency_matrix"], width="stretch", theme=None)
        st.dataframe(analytics["driver_consistency"], width="stretch", hide_index=True)

    with t4:
        st.markdown(
            "<div class='finding-box'><strong>Finding:</strong> Excluding Sprint points, Red Bull improved most on Sundays (+9.55 GP pts/10 & +0.625 positions/10), "
            "followed by McLaren (+6.00 GP pts/10) despite McLaren's slight Q1 widening (-0.081 pp/10).</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["team_sunday_comparison"], width="stretch", theme=None)
        st.dataframe(
            analytics["team_q1_improvement"][
                ["team", "gp_points_total", "sprint_points_total", "gp_pts_gain_10", "sunday_pos_gain_10", "q1_closed_pp10"]
            ].sort_values("gp_pts_gain_10", ascending=False),
            width="stretch",
            hide_index=True,
        )

    with t5:
        st.markdown(
            "<div class='finding-box'><strong>Finding:</strong> Perez led median grid-to-finish gain (+4.0 places, P20 → P16, 0/23 top-10 conversions); "
            "Verstappen (+2.0) converted 3/3 outside-top-10 starts; Lawson (6/9) and Gasly (6/11) led top-10 conversions. All 14 pit-lane starts & 9 DNSs are flagged.</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["ground_gained_bands"], width="stretch", theme=None)
        st.dataframe(analytics["driver_ground_gained"], width="stretch", hide_index=True)

elif page == "4 Key Highlights":
    h1, h2, h3, h4 = st.tabs(
        [
            "1. Red Bull vs McLaren (485–484)",
            "2. Best 5-GP Stretches",
            "3. Reliability & Missed Top-10s",
            "4. Teammate Turnarounds",
        ]
    )
    with h1:
        st.plotly_chart(figures["highlight_constructors_fight"], width="stretch", theme=None)
        st.dataframe(analytics["constructors_fight_rb_mclaren"], width="stretch", hide_index=True)

    with h2:
        st.plotly_chart(figures["highlight_best_5gp"], width="stretch", theme=None)
        st.dataframe(
            analytics["best_5gp_stretches"].sort_values(["entity_type", "window_5gp_points"], ascending=[True, False]),
            width="stretch",
            hide_index=True,
        )

    with h3:
        st.plotly_chart(figures["highlight_missed_t10"], width="stretch", theme=None)
        st.dataframe(analytics["missed_top10_opportunities"], width="stretch", hide_index=True)

    with h4:
        st.plotly_chart(figures["highlight_teammate_turnaround"], width="stretch", theme=None)
        st.dataframe(analytics["teammate_q1_trends"], width="stretch", hide_index=True)

elif page == "Driver & Team Explorer":
    mode = st.segmented_control("Explorer Mode", ["Driver", "Constructor"], default="Driver") or "Driver"
    clean_df = analytics["driver_weekend_clean"]

    if mode == "Driver":
        drivers = sorted(clean_df["driver"].unique().tolist())
        col_sel1, col_sel2 = st.columns(2)
        drv = col_sel1.selectbox("Select Driver (25)", drivers, index=drivers.index("George Russell"))
        cmp_opts = ["AUTO", "NONE"] + drivers
        cmp_mode = col_sel2.selectbox(
            "Compare Against",
            cmp_opts,
            format_func=lambda x: "Auto (Weekend Teammate)" if x == "AUTO" else ("None" if x == "NONE" else x),
        )
        d_stand = analytics["driver_standings"].set_index("driver").loc[drv]
        d_q1 = analytics["driver_q1_improvement"].set_index("driver").loc[drv]
        d_cons = analytics["driver_consistency"].set_index("driver").loc[drv]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Championship", f"P{int(d_stand['championship_rank'])} · {int(d_stand['total_points'])} pts", f"GP {int(d_stand['gp_points'])} + Sprint {int(d_stand['sprint_points'])}")
        slope_str = f"{d_q1['q1_closed_pp10']:+.3f}" if pd.notna(d_q1["q1_closed_pp10"]) else "—"
        k2.metric("Q1 Slope (pp/10)", slope_str, f"n={int(d_q1['n_q1_valid'])} ({'Eligible' if d_q1['eligible_award'] else 'Short stint'})")
        k3.metric("Consistency (IQR)", f"Race {d_cons['race_pos_iqr']:.2f}" if pd.notna(d_cons["race_pos_iqr"]) else "—", f"Q1 IQR {d_cons['q1_gap_iqr']:.3f}" if pd.notna(d_cons["q1_gap_iqr"]) else "—")
        k4.metric("Wins / Podiums / DNFs", f"{int(d_stand['gp_wins'])}W · {int(d_stand['gp_podiums'])}P · {int(d_stand['retirements'])} DNF", f"DNS: {int(d_stand['nonstarts'])}")

        st.plotly_chart(build_driver_explorer_figure(clean_df, drv, cmp_mode), width="stretch", theme=None)
        st.dataframe(
            clean_df[clean_df["driver"] == drv][
                [
                    "round_num",
                    "grand_prix",
                    "team",
                    "qualifying_position_raw",
                    "q1_raw",
                    "q1_gap_pct",
                    "grid_position_num",
                    "is_pit_lane_start",
                    "race_classification_raw",
                    "race_time_gap_or_status",
                    "race_points_num",
                    "sprint_classification_raw",
                    "sprint_points_num",
                ]
            ].sort_values("round_num"),
            width="stretch",
            hide_index=True,
        )
    else:
        teams = analytics["constructor_standings"]["team"].tolist()
        team = st.selectbox("Select Constructor (11)", teams, index=teams.index("Red Bull Racing"))
        c_stand = analytics["constructor_standings"].set_index("team").loc[team]
        t_q1 = analytics["team_q1_improvement"].set_index("team").loc[team]

        k1, k2, k3 = st.columns(3)
        k1.metric("Constructor Standings", f"P{int(c_stand['constructor_rank'])} · {int(c_stand['total_points'])} pts", f"GP {int(c_stand['gp_points'])} + Sprint {int(c_stand['sprint_points'])}")
        k2.metric("Q1 Pace Slope", f"{t_q1['q1_closed_pp10']:+.3f} pp/10", f"GP pts slope: {t_q1['gp_pts_gain_10']:+.2f}/10")
        k3.metric("Poles / Wins / Podiums", f"{int(c_stand['poles'])} · {int(c_stand['gp_wins'])} · {int(c_stand['gp_podiums'])}", f"DNFs: {int(c_stand['retirements'])}")

        st.plotly_chart(build_team_explorer_figure(analytics["team_sunday_trends"], team), width="stretch", theme=None)
        st.dataframe(
            clean_df[clean_df["team"] == team][
                ["round_num", "grand_prix", "driver", "qualifying_position_raw", "q1_gap_pct", "grid_position_num", "is_pit_lane_start", "race_classification_raw", "race_time_gap_or_status", "race_points_num", "sprint_points_num"]
            ].sort_values(["round_num", "grid_position_num"]),
            width="stretch",
            hide_index=True,
        )

elif page == "NYTKM Modeling Backtest":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baseline Grid-Only Brier", f"{msum['mean_brier_grid_only']:.4f}")
    k2.metric("Grid + 3-GP Form Brier", f"{msum['mean_brier_grid_plus_form']:.4f}")
    k3.metric("Overall Delta", f"{msum['overall_diff_form_minus_grid']:+.4f}", f"{msum['weekends_form_improved']}/15 races improved")
    k4.metric("Best Weekend", f"R{int(msum['best_form_weekend']['round_num'])} {msum['best_form_weekend']['grand_prix']}", f"{msum['best_form_weekend']['brier_diff_form_minus_grid']:+.4f}")

    st.plotly_chart(figures["modeling_brier"], width="stretch", theme=None)

    preds_df = modeling["predictions"]
    eval_df = modeling["weekend_eval"]
    rnd_options = ["All (R9-R23)"] + [f"R{int(r.round_num)} {r.grand_prix}" for r in eval_df.itertuples(index=False)]
    sel_rnd = st.selectbox("Inspect Out-of-Sample Predictions by Weekend", rnd_options)
    if sel_rnd == "All (R9-R23)":
        view_df = preds_df.sort_values("brier_improvement_form_over_grid", ascending=False)
    else:
        r_num = int(sel_rnd.split()[0][1:])
        view_df = preds_df[preds_df["round_num"] == r_num].sort_values("grid_position_num")
    st.dataframe(
        view_df[
            [
                "round_num",
                "grand_prix",
                "driver",
                "team",
                "grid_position_num",
                "race_classification_raw",
                "prior3_driver_top10_rate",
                "prior3_team_q1_gap_pct",
                "prob_top10_grid_only",
                "prob_top10_grid_plus_form",
                "actual_top10",
                "brier_improvement_form_over_grid",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

else:
    st.subheader("90-Second Interview Walkthrough")
    st.info(
        "One of the clearest stories in our 2026 review is why qualifying speed alone didn't predict Sunday success—and how Red Bull beat McLaren by 1 point (485–484). "
        "Using DuckDB SQL across all 506 records and Theil–Sen slopes across all three thirds of the calendar, Aston Martin closed the most Q1 gap (+0.44 pp/10) yet scored 7 points total. "
        "Meanwhile McLaren led by 83 points after Italy largely via Sprints (54–20), before Red Bull surged 144 GP points across R15–R19 and outscored McLaren 465–430 on Sundays. "
        "Every headline winner held first in 23/23 leave-one-GP-out checks (21/23 for Q1 consistency), and a strict chronological backtest over Rounds 9–23 cut mean Brier error from 0.1570 to 0.1374."
    )
    st.subheader("SQL Ranking & Cleaning Queries")
    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        with st.expander(sql_file.name):
            st.code(sql_file.read_text(encoding="utf-8"), language="sql")
