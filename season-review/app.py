"""Story-driven Streamlit case study website for the 2026 Formula 1 Season Review."""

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
    page_title="2026 F1 Season Case Study | Enmanuel De Los Santos",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #f8fafc; color: #0f172a; }
      .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }
      .story-hero {
        background: linear-gradient(135deg, #0b1214 0%, #111b1d 55%, #16352f 100%);
        color: #f4f7f1;
        padding: 2.2rem 2.2rem 1.8rem;
        border-radius: 14px;
        border-bottom: 4px solid #5be0b6;
        margin-bottom: 1.5rem;
      }
      .story-kicker {
        font-family: 'SFMono-Regular', Consolas, monospace;
        font-size: 0.76rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #5be0b6;
        margin-bottom: 0.55rem;
      }
      .story-hero h1 {
        color: #f4f7f1;
        font-size: 2.15rem;
        line-height: 1.15;
        margin: 0 0 0.75rem 0;
      }
      .story-hero p {
        color: #d2ded9;
        font-size: 1.04rem;
        line-height: 1.65;
        max-width: 78ch;
        margin: 0;
      }
      .act-header {
        margin-top: 2rem;
        padding-top: 1.25rem;
        border-top: 2px solid #cbd5e1;
      }
      .act-kicker {
        font-family: 'SFMono-Regular', Consolas, monospace;
        font-size: 0.74rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #1d4ed8;
        font-weight: 700;
      }
      .prose-lead {
        font-size: 1.03rem;
        line-height: 1.72;
        color: #1e293b;
        max-width: 82ch;
      }
      .finding-box {
        background: #eff6ff;
        border-left: 4px solid #1d4ed8;
        padding: 0.85rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.75rem 0 1.15rem;
        color: #0f172a;
        line-height: 1.6;
      }
      .caveat-box {
        background: #fef3c7;
        border-left: 4px solid #d97706;
        padding: 0.7rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.65rem 0 1.15rem;
        font-size: 0.92rem;
        color: #78350f;
        line-height: 1.55;
      }
      .quote-box {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #047857;
        border-radius: 8px;
        padding: 0.9rem 1.15rem;
        margin: 0.75rem 0 1.15rem;
        color: #0f172a;
        font-size: 0.96rem;
        line-height: 1.6;
      }
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading validated 2026 F1 database and models...")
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
clean_df = analytics["driver_weekend_clean"]


def render_hero() -> None:
    st.markdown(
        """
        <div class="story-hero">
          <div class="story-kicker">DATA SCIENCE CASE STUDY · 2026 FORMULA 1 WORLD CHAMPIONSHIP · ENMASANTOS.DEV</div>
          <h1>Who Got Faster, Who Delivered Consistently, and When Did the Championship Change?</h1>
          <p>
            By Sunday night in Abu Dhabi, a single championship point separated Red Bull Racing (485) from McLaren (484).
            On the surface, it looked like a finale decided on the final lap. Underneath the surface, 506 driver-weekend
            records across 23 Grands Prix and 6 Sprints tell a much richer story: why raw qualifying gains fooled the standings,
            how Sprints masked a Sunday pace shift, and how three-race form cut pre-race prediction error when penalties scrambled the grid.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Drivers' Title", "Kimi Antonelli", "442 pts · 10 GP wins")
    c2.metric("Constructors' Title", "Mercedes", "736 pts · 13 GP wins")
    c3.metric("P3 Margin", "485 vs 484", "Red Bull +1 in Abu Dhabi")
    c4.metric("Top Q1 Gain", "Aston Martin", "+0.442 pp/10 (23/23 LOO)")
    c5.metric("Top Sunday Surge", "Red Bull Racing", "+9.55 pts/10 (23/23 LOO)")
    c6.metric("Model Brier", f"{msum['mean_brier_grid_plus_form']:.4f}", f"{msum['overall_diff_form_minus_grid']:+.4f} vs Grid-Only")


def render_act_1() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT I · THE DATA FOUNDATION</span></div>', unsafe_allow_html=True)
    st.header("506 Driver-Weekends, Four Hidden Traps, and Zero-Diff Verification")
    st.markdown(
        """
        <p class="prose-lead">
        A team principal reviewing a full championship cannot trust summary tables that blur Sprint points into Grand Prix
        averages, confuse a retirement with a checkered flag, or let one wet qualifying lap skew an entire season trend.
        Before ranking a single team or driver, we ingested all <strong>506 driver-weekend records</strong> (23 Grands Prix,
        25 drivers, 11 constructors, and 132 Sprint appearances) into <strong>DuckDB</strong> and verified zero cell-level
        discrepancies against Formula1.com's official tables and FastF1's 2026 schedule.
        </p>
        """,
        unsafe_allow_html=True,
    )
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Missing Qualifying Rows", "5", "Aus (VER, SAI, STR) · Spain (BEA, STR)")
    t2.metric("Numeric Pos + DNF", "10", "Classified P15–P20 despite retiring")
    t3.metric("Official Pit-Lane Starts", "14", "Extracted from FIA/F1 grid footnotes")
    t4.metric("Mid-Season Seat Changes", "2 Garages", "Red Bull/VCARB (R12–14) · Haas (R19–23)")

    st.markdown(
        "<div class='quote-box'><strong>Why SQL flags come first:</strong> Ten entries in 2026—including Charles Leclerc (P15 DNF) and Kimi Antonelli (P16 DNF) in Barcelona—received a numeric classification despite retiring late. Keeping raw text untouched while exposing separate boolean flags (<code>is_classified</code>, <code>took_flag</code>, <code>is_retirement</code>, <code>is_dns</code>, <code>is_pit_lane_start</code>) ensures reliability and consistency analyses never conflate finishing late with taking the checkered flag.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Inspect the 14 official pit-lane starts & 10 numeric-classification DNFs"):
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption("Official Pit-Lane Starts (parsed from Formula1.com grid notes)")
            st.dataframe(
                clean_df[clean_df["is_pit_lane_start"]][
                    ["round_num", "grand_prix", "driver", "team", "grid_position_num", "race_classification_raw", "race_time_gap_or_status"]
                ].sort_values(["round_num", "grid_position_num"]),
                width="stretch",
                hide_index=True,
            )
        with c_right:
            st.caption("Classified Entries That Still Recorded DNF")
            st.dataframe(
                clean_df[clean_df["is_classified"] & clean_df["is_retirement"]][
                    ["round_num", "grand_prix", "driver", "team", "race_classification_raw", "race_laps_int", "race_time_gap_or_status"]
                ].sort_values("round_num"),
                width="stretch",
                hide_index=True,
            )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(figures["constructor_cumulative"], width="stretch", theme=None)
    with col_b:
        st.plotly_chart(figures["constructor_split"], width="stretch", theme=None)


def render_act_2() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT II · THE QUALIFYING ILLUSION</span></div>', unsafe_allow_html=True)
    st.header("Why Closing the Qualifying Gap Didn't Guarantee Sunday Points")
    st.markdown(
        """
        <p class="prose-lead">
        To measure true one-lap improvement without letting Oliver Bearman's +14.09% outlier lap in Las Vegas distort a linear regression,
        we computed each car's Q1 percentage gap to the round's fastest Q1 time and fit a <strong>Theil–Sen median pairwise slope</strong>
        across all eligible weekends (requiring at least 15 appearances spanning all three thirds of the 23-race calendar).
        The result exposes a striking split between <em>getting closer to the front</em> and <em>scoring on Sundays</em>.
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='finding-box'><strong>Finding:</strong> <strong>Aston Martin</strong> improved fastest in Q1 (<strong>+0.442 pp closed per 10 rounds</strong>, shrinking from 3.36% in T1 to 2.36% in T3; <strong>23/23 LOO</strong>), with <strong>Fernando Alonso (+0.587)</strong> and <strong>Lance Stroll (+0.489)</strong> moving in tandem (+0.004 pp/10 teammate delta—a textbook car gain). Yet Aston Martin scored only <strong>7 points</strong> all year (0.00 pts/10 slope) because 2.36% off P1 still kept them outside Q3. Meanwhile, <strong>Red Bull Racing</strong> (#2 in Q1 closure at +0.129 pp/10) led all teams on Sundays at <strong>+9.55 GP points per 10 rounds</strong> (23/23 LOO).</div>",
        unsafe_allow_html=True,
    )

    tab_q1, tab_drv, tab_sun = st.tabs(["Team Q1 Trajectories", "Driver vs. Teammate Q1 Gain", "Sunday Pace vs. Qualifying"])
    with tab_q1:
        st.plotly_chart(figures["team_q1_trend"], width="stretch", theme=None)
        st.dataframe(analytics["team_q1_improvement"], width="stretch", hide_index=True)
    with tab_drv:
        st.plotly_chart(figures["driver_vs_teammate_gain"], width="stretch", theme=None)
        st.dataframe(analytics["driver_q1_improvement"], width="stretch", hide_index=True)
    with tab_sun:
        st.plotly_chart(figures["team_sunday_comparison"], width="stretch", theme=None)
        st.dataframe(
            analytics["team_q1_improvement"][
                ["team", "gp_points_total", "sprint_points_total", "gp_pts_gain_10", "sunday_pos_gain_10", "q1_closed_pp10"]
            ].sort_values("gp_pts_gain_10", ascending=False),
            width="stretch",
            hide_index=True,
        )


def render_act_3() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT III · THE 485–484 HEIST</span></div>', unsafe_allow_html=True)
    st.header("How McLaren's Sprints Built an 83-Point Cushion—and How Red Bull Erased It")
    st.markdown(
        """
        <p class="prose-lead">
        On paper, Abu Dhabi decided third place: Red Bull Racing outscored McLaren 29–28 to win 485–484.
        When we separate Grand Prix Sundays from the six Sprint Saturdays, the real turning point appears much earlier.
        McLaren scored <strong>54 Sprint points to Red Bull's 20</strong> (+34 Sprint edge) and raced out to an <strong>83-point lead</strong>
        after Round 13 (Italy). Then came Baku.
        </p>
        """,
        unsafe_allow_html=True,
    )
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("McLaren Peak Lead", "+83 pts", "After Round 13 (Italy: 287–204)")
    f2.metric("Sprint Points Split", "54 – 20", "McLaren +34 across 6 Sprints")
    f3.metric("Red Bull R15–R19 Surge", "144 GP pts", "Baku +33 swing · 28.8 pts/race")
    f4.metric("Sunday GP Points Total", "465 – 430", "Red Bull +35 on Sundays overall")

    st.markdown(
        "<div class='finding-box'><strong>The Turning Point (R15–R19):</strong> At Azerbaijan (R15), Oscar Piastri locked up into the Turn 1 escape road after a Safety Car restart while Lando Norris retired in a Turn 1 collision with Alpine—leaving McLaren on <strong>0 points</strong> while Verstappen (P2) and Hadjar (P3) scored 33. Across R15–R19, Red Bull strung together 144 GP points (+8.58/race above its season average), caught McLaren in Austin (355–355), took its first lead in Mexico (+17), survived a Las Vegas/Qatar counterpunch (456–456 tie), and sealed third by 1 point in Abu Dhabi.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(figures["highlight_constructors_fight"], width="stretch", theme=None)

    with st.expander("Explore round-by-round Red Bull vs. McLaren swings & peak 5-GP stretches"):
        st.plotly_chart(figures["highlight_best_5gp"], width="stretch", theme=None)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Red Bull vs. McLaren Weekend Ledger")
            st.dataframe(analytics["constructors_fight_rb_mclaren"], width="stretch", hide_index=True)
        with c2:
            st.caption("Best 5-Consecutive-GP Windows (GP Points Only)")
            st.dataframe(
                analytics["best_5gp_stretches"].sort_values(["entity_type", "window_5gp_points"], ascending=[True, False]),
                width="stretch",
                hide_index=True,
            )


def render_act_4() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT IV · CONSISTENCY & LOST POINTS</span></div>', unsafe_allow_html=True)
    st.header("Steady Midfielders, Deceptive IQRs, and 56 Missed Top-10 Opportunities")
    st.markdown(
        """
        <p class="prose-lead">
        Consistency looks straightforward until retirements hide behind classified finishes. <strong>Nico Hulkenberg</strong> posted
        the tightest race-finish IQR in 2026 (<strong>1.50</strong> around P11 across 19 classifications; <strong>23/23 LOO</strong>),
        narrowly beating world champion <strong>Kimi Antonelli (2.00</strong> around P2). Over one lap, <strong>Lewis Hamilton</strong>
        had the narrowest Q1 spread (<strong>0.336 pp</strong>, 21/23 LOO). Yet <strong>Valtteri Bottas</strong>'s seemingly tight
        3.00 race IQR comes from just 12 classified finishes and <strong>11 DNFs</strong> in 22 starts.
        </p>
        """,
        unsafe_allow_html=True,
    )
    tab_c, tab_g, tab_m = st.tabs(["Consistency Matrix", "Ground Gained by Starting Band", "56 Missed Top-10 Starts"])
    with tab_c:
        st.plotly_chart(figures["consistency_matrix"], width="stretch", theme=None)
        st.dataframe(analytics["driver_consistency"], width="stretch", hide_index=True)
    with tab_g:
        st.markdown(
            "<div class='finding-box'><strong>Starting-Band Context:</strong> Regular backmarker <strong>Sergio Perez</strong> gained the most places per start (+4.0 median, P20 → P16) but converted 0 of 23 starts into points. Front-runner <strong>Max Verstappen</strong> (+2.0 median) converted <strong>3 of 3</strong> starts outside the top 10 into top-10 finishes, while <strong>Liam Lawson (6/9 = 66.7%)</strong> and <strong>Pierre Gasly (6/11 = 54.5%)</strong> led total outside-top-10 recoveries.</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["ground_gained_bands"], width="stretch", theme=None)
        st.dataframe(analytics["driver_ground_gained"], width="stretch", hide_index=True)
    with tab_m:
        st.markdown(
            "<div class='finding-box'><strong>Verified Causes:</strong> Across 230 top-10 grid slots, <strong>56</strong> scored zero Sunday points (26 classified outside P10, 26 DNFs, 4 DNSs). Rookie <strong>Arvid Lindblad</strong> lost 8 of 15 top-10 starts (Canada DNS, Vegas SC spin, Qatar Lap 1 damage with Lawson, Abu Dhabi Lap 1 collision with Gasly); title contenders lost major points to Australia/China DNS &amp; Hungary gearbox (Piastri), Monaco PU &amp; Silverstone DRS (Verstappen), and Canada battery &amp; Bahrain PU failures (Russell).</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(figures["highlight_missed_t10"], width="stretch", theme=None)
        st.dataframe(analytics["missed_top10_opportunities"], width="stretch", hide_index=True)


def render_act_5() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT V · TEAMMATE BATTLES & SEAT SWAPS</span></div>', unsafe_allow_html=True)
    st.header("Russell's Q1 Surge vs. Antonelli's Sunday Control—and Two Mid-Season Swaps")
    st.markdown(
        """
        <p class="prose-lead">
        Evaluating teammates required splitting every seat change into its own stint sample. At Mercedes,
        <strong>George Russell</strong> authored the largest Q1 turnaround on the grid (<strong>+0.266 pp/10 rounds</strong> vs.
        <strong>Kimi Antonelli</strong>, turning a +0.225% T1 deficit into a -0.214% T3 edge and winning 9 of the last 12 Q1 duels).
        Yet Antonelli still claimed final qualifying head-to-head (<strong>13–10</strong>) and dominated Sundays (<strong>15–6</strong>),
        underscoring why Q1 speed and race-day execution must be tracked together.
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(figures["highlight_teammate_turnaround"], width="stretch", theme=None)
    st.dataframe(analytics["teammate_q1_trends"], width="stretch", hide_index=True)


def render_act_6() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT VI · PREDICTIVE MODELING FOR NYTKM</span></div>', unsafe_allow_html=True)
    st.header("Teaching a Pre-Race Model What Starting Grid Penalties Hide")
    st.markdown(
        """
        <p class="prose-lead">
        Once the official starting grid is published, do the preceding three Grands Prix still help forecast a top-ten finish?
        Using <strong>Rounds 1–8</strong> as the initial training window and expanding chronologically through <strong>Rounds 9–23</strong>
        (330 out-of-sample starts, with all imputation and scaling fit strictly on prior rounds), adding driver prior-3-GP
        top-10 rate and team prior-3-GP Q1 gap beat the grid-only logistic baseline in <strong>12 of 15 weekends</strong>
        (mean Brier <strong>0.1374 vs. 0.1570</strong>, <strong>-0.0196</strong>).
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='finding-box'><strong>Brazil Spotlight (-0.1120 Brier Improvement):</strong> In Round 20 (Brazil), 30- and 75-place PU penalties pushed Max Verstappen (P21) and Lewis Hamilton (P20) to the back row. The grid-only model gave them 7.8% and 9.6% odds of scoring points; the recent-form model gave them 37.1% and 46.4% as they recovered to P2 and P9. Conversely, in Round 12 (Netherlands), confident prior form slightly hurt (+0.0240) when P7 starter Verstappen crashed on Lap 1.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(figures["modeling_brier"], width="stretch", theme=None)

    preds_df = modeling["predictions"]
    eval_df = modeling["weekend_eval"]
    rnd_options = ["Biggest Form Wins & Misses (Top 15)", "All Test Starts (330 rows)"] + [
        f"R{int(r.round_num)} {r.grand_prix}" for r in eval_df.itertuples(index=False)
    ]
    sel_rnd = st.selectbox("Inspect Chronological Out-of-Sample Predictions", rnd_options)
    if sel_rnd == "Biggest Form Wins & Misses (Top 15)":
        view_df = pd.concat(
            [
                preds_df.sort_values("brier_improvement_form_over_grid", ascending=False).head(10),
                preds_df.sort_values("brier_improvement_form_over_grid", ascending=True).head(5),
            ],
            ignore_index=True,
        )
    elif sel_rnd == "All Test Starts (330 rows)":
        view_df = preds_df.sort_values(["round_num", "grid_position_num"])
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


def render_act_7() -> None:
    st.markdown('<div class="act-header"><span class="act-kicker">ACT VII · EXPLORER, ROBUSTNESS AUDIT & WALKTHROUGH</span></div>', unsafe_allow_html=True)
    st.header("Explore Any Driver or Constructor, Audit Robustness, and Read the SQL")

    mode = st.segmented_control("Explorer Mode", ["Driver", "Constructor"], default="Driver") or "Driver"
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

    st.subheader("Leave-One-GP-Out Robustness Audit (23 Iterations per Ranking)")
    st.dataframe(analytics["leave_one_gp_out_checks"], width="stretch", hide_index=True)

    st.subheader("90-Second Interview Walkthrough")
    st.info(
        "One of the clearest stories in our 2026 review is why qualifying speed alone didn't predict Sunday success—and how Red Bull beat McLaren by 1 point (485–484). "
        "Using DuckDB SQL across all 506 records and Theil–Sen slopes across all three thirds of the calendar, Aston Martin closed the most Q1 gap (+0.44 pp/10) yet scored 7 points total. "
        "Meanwhile McLaren led by 83 points after Italy largely via Sprints (54–20), before Red Bull surged 144 GP points across R15–R19 and outscored McLaren 465–430 on Sundays. "
        "Every headline winner held first in 23/23 leave-one-GP-out checks (21/23 for Q1 consistency), and a strict chronological backtest over Rounds 9–23 cut mean Brier error from 0.1570 to 0.1374."
    )

    with st.expander("DuckDB SQL Views & Limitations"):
        st.markdown(
            "- **Limitations:** Q1 gaps reflect single-session lap times without fuel-load, track-evolution, or traffic adjustments; tyre/pit strategies are outside the core pipeline; backtesting covers 15 weekends (330 starts).\n"
            f"- **Verified Input:** `F1_2026_Driver_Weekend_Data.csv` (SHA-256 `{str(manifest.get('inputs', {}).get('raw_csv', {}).get('sha256', ''))[:16]}…`), matched at 0 diffs against Formula1.com."
        )
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            st.caption(sql_file.name)
            st.code(sql_file.read_text(encoding="utf-8"), language="sql")


CHAPTERS = [
    "Full Case Study (Scroll All Acts)",
    "Act I · Data Foundation",
    "Act II · Qualifying Illusion",
    "Act III · 485–484 Championship Fight",
    "Act IV · Consistency & Missed Points",
    "Act V · Teammate Turnaround",
    "Act VI · NYTKM Modeling Backtest",
    "Act VII · Explorer & SQL Audit",
]

with st.sidebar:
    st.markdown("### 2026 F1 Case Study")
    st.caption("Built for **enmasantos.dev** · DuckDB + SciPy + scikit-learn + Plotly")
    selected_view = st.radio("Story Navigation", CHAPTERS, index=0)
    st.divider()
    st.markdown("**Portfolio & Downloads**")
    st.link_button("Portfolio: enmasantos.dev", "https://enmasantos.dev/", width="stretch")
    if REPORT_HTML_PATH.exists():
        st.download_button(
            "Download Offline HTML Report",
            data=REPORT_HTML_PATH.read_bytes(),
            file_name="f1_2026_season_review.html",
            mime="text/html",
            width="stretch",
        )
    if RAW_CSV_PATH.exists():
        st.download_button(
            "Download Season CSV (506 rows)",
            data=RAW_CSV_PATH.read_bytes(),
            file_name="F1_2026_Driver_Weekend_Data.csv",
            mime="text/csv",
            width="stretch",
        )

render_hero()
if selected_view == "Full Case Study (Scroll All Acts)":
    render_act_1()
    render_act_2()
    render_act_3()
    render_act_4()
    render_act_5()
    render_act_6()
    render_act_7()
elif selected_view == "Act I · Data Foundation":
    render_act_1()
elif selected_view == "Act II · Qualifying Illusion":
    render_act_2()
elif selected_view == "Act III · 485–484 Championship Fight":
    render_act_3()
elif selected_view == "Act IV · Consistency & Missed Points":
    render_act_4()
elif selected_view == "Act V · Teammate Turnaround":
    render_act_5()
elif selected_view == "Act VI · NYTKM Modeling Backtest":
    render_act_6()
elif selected_view == "Act VII · Explorer & SQL Audit":
    render_act_7()
