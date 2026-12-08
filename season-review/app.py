"""Interactive 2026 Formula 1 season review."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SEASON_REVIEW_DIR = Path(__file__).resolve().parent
if str(SEASON_REVIEW_DIR) not in sys.path:
    sys.path.insert(0, str(SEASON_REVIEW_DIR))

from src.analytics import QUALIFYING_SESSIONS, build_qualifying_sessions, run_analytics
from src.charts import (
    build_all_season_figures,
    build_driver_explorer_figure,
    build_driver_pace_figure,
    build_sunday_comparison_figure,
    build_team_explorer_figure,
    build_team_pace_figure,
)
from src.config import DUCKDB_PATH, MIN_IMPROVEMENT_ROUNDS, RAW_CSV_PATH, SQL_DIR, TOTAL_ROUNDS
from src.ingest import run_ingestion
from src.modeling import run_modeling_backtest
from src.report import render_html_report

st.set_page_config(
    page_title="2026 F1 Season Review | Enmanuel De Los Santos",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html(SEASON_REVIEW_DIR / "dashboard.css")


@st.cache_data(show_spinner="Loading the 2026 season…")
def load_season():
    if not DUCKDB_PATH.exists():
        run_ingestion()
    analytics = run_analytics()
    modeling = run_modeling_backtest()
    qualifying = build_qualifying_sessions(analytics["driver_weekend_clean"], analytics["teammate_turnaround_series"])
    return analytics, modeling, build_all_season_figures(analytics, modeling), qualifying


analytics, modeling, figures, qualifying = load_season()
entries = analytics["driver_weekend_clean"]
team_standings = analytics["constructor_standings"].sort_values("constructor_rank")
driver_standings = analytics["driver_standings"].sort_values("championship_rank")
team_pace = analytics["team_q1_improvement"]
driver_pace = analytics["driver_q1_improvement"]
team_names = team_standings["team"].tolist()
driver_names = sorted(driver_standings["driver"].tolist())


def stats(*cards: tuple[str, str, str]) -> None:
    content = "".join(
        '<div class="stat-card">'
        f"<span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(detail)}</small></div>"
        for label, value, detail in cards
    )
    st.html(f'<div class="stat-grid">{content}</div>')


def table(
    frame: pd.DataFrame,
    columns: dict[str, str | tuple[str, str]],
    label: str,
    *,
    compact: bool = False,
) -> None:
    """Render a readable view of the selected columns, with labels in each mobile row."""
    if frame.empty:
        st.caption("No results for this selection.")
        return

    specs = [
        (spec, "") if isinstance(spec, str) else spec
        for spec in columns.values()
    ]
    headers = "".join(
        f'<th scope="col" role="columnheader" class="{"numeric" if fmt else ""}">{escape(name)}</th>'
        for name, fmt in specs
    )
    rows = []
    for row in frame[list(columns)].itertuples(index=False, name=None):
        cells = []
        for value, (name, fmt) in zip(row, specs):
            if pd.isna(value):
                value_text = "—"
            elif isinstance(value, bool):
                value_text = "Yes" if value else "No"
            else:
                value_text = format(value, fmt)
            cells.append(
                f'<td role="cell" class="{"numeric" if fmt else ""}">'
                f'<span class="dashboard-cell-label" aria-hidden="true">{escape(name)}</span>'
                f"{escape(value_text)}</td>"
            )
        rows.append(f'<tr role="row">{"".join(cells)}</tr>')

    style = "dashboard-table" if compact else "dashboard-table is-detailed"
    st.html(
        f'<table class="{style}" role="table" aria-label="{escape(label)}">'
        f'<thead role="rowgroup"><tr role="row">{headers}</tr></thead>'
        f'<tbody role="rowgroup">{"".join(rows)}</tbody></table>'
    )


def chart(figure: go.Figure, title: str, caption: str = "") -> None:
    """Keep chart titles in the page flow so they wrap at any width."""
    figure = go.Figure(figure)
    figure.update_layout(
        title_text=None,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": "#35445a"},
        margin={"l": 46, "r": 16, "t": 26, "b": 52, "autoexpand": True},
        legend={"orientation": "h", "x": 0, "xanchor": "left", "y": -0.17, "yanchor": "top"},
        hoverlabel={"font_size": 12, "namelength": -1},
    )
    figure.update_annotations(font_size=12, font_color="#35445a")
    for axis in (*figure.select_xaxes(), *figure.select_yaxes()):
        axis.update(automargin=True, gridcolor="#e9edf3", tickfont_size=11, title_font_size=11)
    for axis in figure.select_xaxes():
        if axis.title.text == "Round":
            axis.update(tickmode="linear", tick0=1, dtick=4, tickangle=0)
    with st.container(border=True):
        st.subheader(title)
        if caption:
            st.caption(caption)
        st.plotly_chart(
            figure,
            theme=None,
            config={"displaylogo": False, "scrollZoom": False},
            alt=title,
        )


def selection(label: str, options: list[str], *, key: str) -> str:
    return st.segmented_control(label, options, default=options[0], required=True, key=key)


def overview() -> None:
    st.html(
        """
        <div class="season-hero">
          <h1>2026 F1 Season Review</h1>
          <p>How qualifying pace, race consistency, and a one-point fight for third shaped the season.</p>
          <p class="season-byline">Enmanuel De Los Santos · 23 Grands Prix · 6 Sprints</p>
        </div>
        """
    )
    champion = driver_standings.iloc[0]
    winner = team_standings.iloc[0]
    stats(
        ("Drivers’ champion", champion.driver, f"{champion.total_points:.0f} points · {champion.gp_wins:.0f} GP wins"),
        ("Constructors’ champion", winner.team, f"{winner.total_points:.0f} points · {winner.gp_wins:.0f} GP wins"),
        ("Fight for third", "485–484", "Red Bull Racing edged McLaren in Abu Dhabi"),
    )

    st.header("The championship by round")
    selected_teams = st.multiselect(
        "Teams to compare", team_names, default=team_names[:4], max_selections=4,
        help="Choose up to four teams. Points include Grands Prix and Sprints.",
    )
    cumulative = figures["constructor_cumulative"]
    if selected_teams:
        selected_traces = [trace for trace in cumulative.data if trace.name in selected_teams]
        chart(go.Figure(data=selected_traces, layout=cumulative.layout), "Cumulative constructor points")
    else:
        st.info("Choose a team to show its season points.")

    standing_type = selection("Standings", ["Constructors", "Drivers"], key="standings_type")
    point_columns = {"gp_points": ("GP", ".0f"), "sprint_points": ("Sprint", ".0f"), "total_points": ("Total", ".0f")}
    if standing_type == "Constructors":
        table(team_standings, {"team": "Team", **point_columns}, "Final constructor standings", compact=True)
    else:
        table(driver_standings, {"driver": "Driver", **point_columns}, "Final driver standings", compact=True)


def compare_sessions(summaries: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Pair each displayed estimate with the number of weekends behind it."""
    cells = []
    for session, summary in summaries.items():
        view = summary[names].copy()
        view["session"] = session
        view["display"] = [
            f"{row.gap_closed_pp10:+.3f} · {row.n_rounds}" if row.eligible else f"{row.n_rounds} rounds"
            for row in summary.itertuples(index=False)
        ]
        cells.append(view)
    return pd.concat(cells).pivot(index=names, columns="session", values="display").reset_index()


def pace() -> None:
    st.title("Who got faster?")
    session = selection("Qualifying session", list(QUALIFYING_SESSIONS), key="pace_session")
    segment = qualifying[session]
    teams = segment["teams"]
    drivers = segment["drivers"]
    st.caption(
        f"{int(teams['eligible'].sum())} of {len(teams)} teams and "
        f"{int(drivers['eligible'].sum())} of {len(drivers)} drivers qualify for the {session} rankings. "
        "Q1 is the full-grid benchmark."
    )
    view = selection("Pace measure", ["Teams", "Drivers", "Race results"], key="pace_view")
    ranked = drivers if view == "Drivers" else teams
    label = "driver" if view == "Drivers" else "team"
    leader = ranked.iloc[0]
    st.markdown(
        f"**{leader[label]}** closed the {session} gap to the front fastest "
        f"at **{leader.gap_closed_pp10:+.3f} percentage points per 10 rounds** "
        f"across {leader.n_rounds} timed weekends."
    )

    ranked_teams = teams.assign(gap_closed_pp10=teams["gap_closed_pp10"].where(teams["eligible"]))
    if view == "Teams":
        timed_teams = teams.loc[teams["n_rounds"] > 0, "team"].tolist()
        default_teams = ["Aston Martin", "Red Bull Racing", "McLaren"] if session == "Q1" else timed_teams[:3]
        selected = st.multiselect(
            "Teams to compare", timed_teams, default=default_teams, max_selections=4,
            key=f"pace_teams_{session}", wrap=True,
        )
        if selected:
            chart(
                build_team_pace_figure(segment["team_rounds"], teams[teams["team"].isin(selected)], session),
                f"Gap to the fastest {session} lap",
                "Dots mark timed weekends. Trend lines require at least 15 weekends spanning all three calendar thirds.",
            )
        else:
            st.info("Choose a team to show its qualifying times.")
        table(ranked_teams, {
            "team": "Team", "rank": ("Rank", ".0f"), "gap_closed_pp10": ("Gain (pp / 10 rounds)", "+.3f"),
            "n_rounds": ("Timed rounds", ".0f"), "both_cars": ("Both cars", ".0f"),
        }, "Team qualifying improvement")
    elif view == "Drivers":
        paired = segment["pairs"].loc[lambda frame: frame["eligible"]]
        chart(
            build_driver_pace_figure(drivers, paired, session),
            f"{session} driver gains against the field and teammate",
            "Gains are per 10 rounds. Both the driver and the teammate pairing must meet the coverage threshold.",
        )
        ranked_drivers = drivers.assign(gap_closed_pp10=drivers["gap_closed_pp10"].where(drivers["eligible"]))
        table(ranked_drivers, {
            "driver": "Driver", "latest_team": "Team", "rank": ("Rank", ".0f"),
            "gap_closed_pp10": ("Gain (pp / 10 rounds)", "+.3f"), "n_rounds": ("Timed rounds", ".0f"),
        }, "Driver qualifying improvement")
    else:
        results = ranked_teams.merge(team_pace[["team", "gp_pts_gain_10", "gp_points_total"]], on="team")
        chart(
            build_sunday_comparison_figure(analytics["team_sunday_trends"], results.dropna(subset=["rank"]), session),
            f"{session} pace and Grand Prix results",
            "Race averages use five Grands Prix and exclude Sprint points. The final plot compares race and qualifying trends.",
        )
        table(results.sort_values("gp_pts_gain_10", ascending=False), {
            "team": "Team", "gap_closed_pp10": (f"{session} gain (pp)", "+.3f"),
            "gp_pts_gain_10": ("GP points gain", "+.2f"), "gp_points_total": ("GP points", ".0f"),
        }, "Team Grand Prix trends")

    with st.expander("Compare Q1, Q2 and Q3"):
        group = "drivers" if view == "Drivers" else "teams"
        comparison = compare_sessions({name: result[group] for name, result in qualifying.items()}, [label])
        if group == "drivers":
            hamilton = [
                result["drivers"].set_index("driver").loc["Lewis Hamilton", "gap_closed_pp10"]
                for result in qualifying.values()
            ]
            st.write(
                f"Lewis Hamilton’s pace trend was **{hamilton[0]:+.3f}** in Q1, "
                f"**{hamilton[1]:+.3f}** in Q2, and **{hamilton[2]:+.3f}** in Q3."
            )
        else:
            q1_gain = qualifying["Q1"]["teams"].set_index("team").loc["Red Bull Racing", "gap_closed_pp10"]
            q3_gain = qualifying["Q3"]["teams"].set_index("team").loc["Red Bull Racing", "gap_closed_pp10"]
            st.write(
                f"Red Bull’s gain rose from **{q1_gain:+.3f}** in Q1 to **{q3_gain:+.3f}** in Q3. "
                "McLaren and Ferrari both went from losing ground in Q1 to closing the gap in Q3."
            )
        st.caption("Each ranked cell shows percentage points closed per 10 rounds followed by the number of timed weekends.")
        table(
            comparison, {label: label.capitalize(), "Q1": "Q1", "Q2": "Q2", "Q3": "Q3"},
            f"{label.capitalize()} gains across qualifying sessions",
        )

    with st.expander("How qualifying pace is measured"):
        st.write(
            "Each lap is compared with the fastest published time from the same segment at the same Grand Prix. "
            "A team’s weekend value averages its timed cars. The Theil–Sen slope measures the change in that gap "
            "per 10 rounds. Positive values mean the gap closed. Rankings require at least 15 timed weekends "
            "and coverage in each third of the calendar."
        )
        st.write(
            "The field gets smaller in Q2 and Q3 as drivers are eliminated. Some teams appear with one timed car "
            "or at a limited set of circuits. Track conditions, traffic, and run plans can affect the trends."
        )


def championship() -> None:
    st.title("The one-point fight for third")
    st.markdown(
        "McLaren led Red Bull by **83 points** after Italy. Baku delivered a **33-point swing** for Red Bull. "
        "They reached Abu Dhabi tied, where Red Bull outscored McLaren **29–28** to take third."
    )
    stats(
        ("Final standings", "485–484", "Red Bull Racing over McLaren"),
        ("McLaren’s Sprint edge", "34 points", "54 Sprint points to Red Bull’s 20"),
        ("Red Bull’s GP edge", "35 points", "465 Grand Prix points to McLaren’s 430"),
    )
    chart(
        figures["highlight_constructors_fight"], "How the lead changed",
        "Values above zero favor Red Bull. The lower panel shows the points swing at each weekend.",
    )
    with st.expander("Round-by-round points"):
        fight = analytics["constructors_fight_rb_mclaren"]
        table(fight, {
            "grand_prix": "Grand Prix", "rb_cum_total_pts": ("Red Bull", ".0f"),
            "mclaren_cum_total_pts": ("McLaren", ".0f"), "rb_cum_lead": ("Red Bull lead", "+.0f"),
            "total_swing_rb_minus_mcl": ("Weekend swing", "+.0f"),
        }, "Red Bull and McLaren points by round")

    st.header("Best five-race runs")
    entity = selection("Compare", ["Constructors", "Drivers"], key="streak_type")
    stretches = analytics["best_5gp_stretches"]
    stretches = stretches[stretches["entity_type"] == entity[:-1]].sort_values("window_5gp_points", ascending=False)
    table(stretches, {
        "entity": entity[:-1], "start_grand_prix": "First race", "end_grand_prix": "Last race",
        "window_5gp_points": ("GP points", ".0f"), "window_5gp_avg": ("Points / race", ".1f"),
    }, f"Best five-race runs for {entity.lower()}")


def consistency() -> None:
    st.title("Who delivered consistently?")
    view = selection("Race outcomes", ["Consistency", "Places gained", "Missed points"], key="outcomes_view")
    if view == "Consistency":
        st.markdown(
            "**Nico Hulkenberg** had the smallest spread in race classifications, with a median finish of P11. "
            "**Lewis Hamilton** recorded the smallest qualifying spread. Compare retirements and sample sizes alongside both."
        )
        matrix = go.Figure(figures["consistency_matrix"])
        matrix.update_traces(mode="markers", marker_colorbar_thickness=10, marker_colorbar_len=0.72)
        chart(matrix, "Race and qualifying consistency", "The interquartile range (IQR) measures the middle half of results. Smaller values mean steadier results.")
        table(analytics["driver_consistency"].sort_values(["eligible_race_consistency", "race_pos_iqr"], ascending=[False, True]), {
            "driver": "Driver", "race_pos_median": ("Median finish", ".1f"),
            "race_pos_iqr": ("Finish IQR", ".2f"), "q1_gap_iqr": ("Q1 IQR (pp)", ".3f"),
            "n_classified": ("Classified", ".0f"), "n_retirements": ("DNFs", ".0f"),
        }, "Driver consistency")
    elif view == "Places gained":
        st.markdown(
            "**Sergio Perez** gained a median of four places and scored zero points. "
            "**Max Verstappen** turned all three starts outside the top ten into points finishes."
        )
        band = st.selectbox("Starting positions", ["P1-P5", "P6-P10", "P11-P15", "P16-P22"])
        bands = analytics["ground_gained_by_band"]
        band_rows = bands.loc[(bands["starting_band"] == band) & bands["median_places_gained"].notna()].sort_values("median_places_gained")
        bars = go.Figure(go.Bar(
            y=band_rows["driver"], x=band_rows["median_places_gained"],
            orientation="h", marker_color="#32658f", customdata=band_rows["eligible_starts"],
            hovertemplate="%{y}<br>%{x:+.1f} places · %{customdata} eligible starts<extra></extra>",
        ))
        bars.update_layout(height=max(310, len(band_rows) * 23 + 85), xaxis_title="Median places gained")
        chart(bars, f"Places gained from {band}")
        table(analytics["driver_ground_gained"], {
            "driver": "Driver", "median_places_gained": ("Median gain", "+.1f"),
            "eligible_starts": ("Starts counted", ".0f"), "starts_outside_top10": ("Starts outside top ten", ".0f"),
            "outside_top10_to_top10": ("Recovered to top ten", ".0f"),
        }, "Driver grid-to-finish performance")
    else:
        st.markdown(
            "**56 of 230 top-ten grid slots** scored zero Grand Prix points. "
            "There were 26 classified results outside the points, 26 retirements, and four non-starts."
        )
        chart(figures["highlight_missed_t10"], "Top-ten grid slots that scored zero")
        with st.expander("Review every missed opportunity"):
            table(analytics["missed_top10_opportunities"], {
                "driver": "Driver", "grand_prix": "Grand Prix", "grid_position_num": ("Grid", ".0f"),
                "race_classification_raw": "Result", "documented_cause": "Reported cause",
            }, "Missed points from a top-ten grid slot")


def teammates() -> None:
    st.title("Teammate battles")
    session = selection("Qualifying session", list(QUALIFYING_SESSIONS), key="teammate_session")
    team = st.selectbox("Constructor", team_names)
    segment = qualifying[session]
    team_pairs = segment["pairs"].loc[lambda frame: frame["team"] == team].copy()
    st.caption(
        f"{int(segment['pairs']['eligible'].sum())} of {len(segment['pairs'])} season pairings "
        f"meet the {session} threshold of {MIN_IMPROVEMENT_ROUNDS} shared timed weekends "
        "across all three calendar thirds."
    )

    pair_keys = ["driver", "teammate"]
    comparison = compare_sessions(
        {name: result["pairs"].loc[result["pairs"]["team"] == team] for name, result in qualifying.items()},
        pair_keys,
    )
    if team == "Mercedes":
        russell = [
            result["pairs"].set_index(["driver", "teammate"]).loc[("George Russell", "Kimi Antonelli")]
            for result in qualifying.values()
        ]
        st.markdown(
            f"**George Russell** closed on **Kimi Antonelli** by **{russell[0].gap_closed_pp10:+.3f}** in Q1, "
            f"**{russell[1].gap_closed_pp10:+.3f}** in Q2, and **{russell[2].gap_closed_pp10:+.3f}** in Q3, "
            "measured in percentage points per 10 rounds. Antonelli led their final qualifying record 13–10 "
            "and their Grand Prix record 15–6."
        )
        pairing = team_pairs.iloc[0]
        st.caption(
            f"Russell’s mean {session} gap to Antonelli went from {pairing.early_gap_pct:+.3f} pp "
            f"in the first third to {pairing.late_gap_pct:+.3f} pp in the last third."
        )

    races = segment["pair_rounds"]
    trend = go.Figure()
    for pair in team_pairs.loc[team_pairs["n_rounds"] > 0].itertuples(index=False):
        laps = races.loc[
            (races["team"] == team) & (races["driver"] == pair.driver) & (races["teammate"] == pair.teammate)
        ].set_index("round_num").reindex(range(1, TOTAL_ROUNDS + 1))
        trend.add_scatter(
            x=laps.index, y=laps["gap_pct"], mode="lines+markers",
            name=f"{pair.driver.split()[-1]} / {pair.teammate.split()[-1]}",
            customdata=laps["grand_prix"],
            hovertemplate=f"{pair.driver} vs {pair.teammate}<br>%{{customdata}} · %{{y:+.3f}} pp<extra></extra>",
        )
    if trend.data:
        trend.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        trend.update_layout(height=365, xaxis_title="Round", yaxis_title=f"{session} gap (pp)")
        chart(
            trend, f"{team} {session} head-to-head",
            "Below zero, the first-named driver was faster. Breaks in the line mark weekends without two comparable laps.",
        )
    else:
        st.info(f"{team} had zero weekends with both teammates timed in {session}.")

    team_pairs["pair"] = team_pairs["driver"] + " / " + team_pairs["teammate"]
    team_pairs["gain"] = team_pairs["gap_closed_pp10"].where(team_pairs["eligible"])
    team_pairs["lap_record"] = (
        team_pairs["driver_wins"].astype(str) + "–" + team_pairs["teammate_wins"].astype(str)
    ).where(team_pairs["n_rounds"] > 0)
    st.caption("A positive gain means the first driver closed on the second. Lap records follow the same order.")
    table(team_pairs, {
        "pair": "Pairing", "n_rounds": ("Shared rounds", ".0f"),
        "gain": ("Gain (pp / 10 rounds)", "+.3f"), "lap_record": f"{session} lap wins", "eligible": "Eligible",
    }, f"{team} teammate results")

    with st.expander("Compare Q1, Q2 and Q3"):
        comparison["pair"] = comparison["driver"] + " / " + comparison["teammate"]
        st.caption("Each gain is in percentage points per 10 rounds, followed by the number of shared timed weekends.")
        table(comparison, {"pair": "Pairing", "Q1": "Q1", "Q2": "Q2", "Q3": "Q3"}, f"{team} gains by session")

    with st.expander("Final qualifying and race records"):
        records = analytics["teammate_q1_trends"]
        records = records.loc[records["team"] == team].assign(pair=lambda frame: frame["driver_a"] + " / " + frame["driver_b"])
        table(records, {"pair": "Pairing", "qual_pos_h2h": "Final qualifying", "race_cls_h2h": "Grand Prix"}, f"{team} season head-to-head")


def predictions() -> None:
    st.title("Predicting a top-ten finish")
    st.markdown(
        "Does recent form improve a forecast once the starting grid is known? "
        "Two logistic regressions were tested race by race. The second added the driver’s top-ten rate "
        "and their team’s Q1 gap over the previous three Grands Prix."
    )
    result = modeling["summary"]
    stats(
        ("Grid only", f"{result['mean_brier_grid_only']:.4f}", "Mean Brier score"),
        ("Grid + recent form", f"{result['mean_brier_grid_plus_form']:.4f}", "Mean Brier score"),
        ("Form model won", f"{result['weekends_form_improved']} / {result['test_weekends']}", "Held-out race weekends"),
    )
    chart(figures["modeling_brier"], "Out-of-sample prediction error", "Lower Brier scores indicate better forecasts. A negative change favors recent form.")
    with st.expander("Brazil Grand Prix case study"):
        st.write(
            "Grid penalties put Verstappen and Hamilton near the back. The grid-only model gave them "
            "8% and 10% chances of finishing in the top ten. Recent form raised those estimates to 37% "
            "and 46%. They finished second and ninth."
        )

    predictions_frame = modeling["predictions"]
    evaluation = modeling["weekend_eval"]
    highlights = "Largest gains and misses"
    rounds = {f"R{r.round_num} · {r.grand_prix}": r.round_num for r in evaluation.itertuples()}
    selected = st.selectbox("Predictions to inspect", [highlights, *rounds])
    if selected == highlights:
        gains = predictions_frame.sort_values("brier_improvement_form_over_grid", ascending=False)
        chosen = pd.concat([gains.head(5), gains.tail(5)])
    else:
        chosen = predictions_frame.loc[predictions_frame["round_num"] == rounds[selected]].sort_values("grid_position_num")
    table(chosen, {
        "driver": "Driver", "grand_prix": "Grand Prix", "grid_position_num": ("Grid", ".0f"),
        "race_classification_raw": "Finish", "prob_top10_grid_only": ("Grid only", ".1%"),
        "prob_top10_grid_plus_form": ("Grid + form", ".1%"),
        "brier_improvement_form_over_grid": ("Brier gain", "+.4f"),
    }, "Top-ten probabilities by driver")
    st.download_button("Download all model predictions", predictions_frame.to_csv(index=False), "f1_2026_predictions.csv", "text/csv", on_click="ignore")


def show_driver() -> None:
    left, right = st.columns(2)
    driver = left.selectbox("Driver", driver_names, index=driver_names.index("George Russell"))
    names = ["Weekend teammate", "None", *[name for name in driver_names if name != driver]]
    comparison = right.selectbox("Compare qualifying with", names)
    record = driver_standings.set_index("driver").loc[driver]
    pace_record = driver_pace.set_index("driver").loc[driver]
    stats(
        ("Championship", f"P{record.championship_rank} · {record.total_points:.0f} pts", driver),
        ("Grand Prix results", f"{record.gp_wins:.0f} wins · {record.gp_podiums:.0f} podiums", f"{record.retirements:.0f} retirements"),
        ("Q1 gap closed", f"{pace_record.q1_closed_pp10:+.3f} pp" if pd.notna(pace_record.q1_closed_pp10) else "—",
         f"Per 10 rounds · {pace_record.n_q1_valid} Q1 observations"),
    )
    comparison = {"Weekend teammate": "AUTO", "None": "NONE"}.get(comparison, comparison)
    chart(build_driver_explorer_figure(entries, driver, comparison), f"{driver} by round", "A cross marks a retirement or non-start. A diamond marks a pit-lane start.")
    with st.expander("Driver results by round"):
        table(entries[entries["driver"] == driver].sort_values("round_num"), {
            "grand_prix": "Grand Prix", "team": "Team", "q1_gap_pct": ("Q1 gap (%)", ".2f"),
            "grid_position_num": ("Grid", ".0f"), "race_classification_raw": "Finish",
            "race_time_gap_or_status": "Time or status", "race_points_num": ("GP points", ".0f"),
            "sprint_points_num": ("Sprint points", ".0f"),
        }, f"{driver} results")


def show_constructor() -> None:
    team = st.selectbox("Constructor", team_names, index=team_names.index("Red Bull Racing"))
    record = team_standings.set_index("team").loc[team]
    pace_record = team_pace.set_index("team").loc[team]
    stats(
        ("Championship", f"P{record.constructor_rank} · {record.total_points:.0f} pts", team),
        ("Grand Prix results", f"{record.gp_wins:.0f} wins · {record.gp_podiums:.0f} podiums", f"{record.poles:.0f} poles"),
        ("Q1 gap closed", f"{pace_record.q1_closed_pp10:+.3f} pp", "Per 10 rounds"),
    )
    chart(build_team_explorer_figure(analytics["team_sunday_trends"], team), f"{team} by round")
    with st.expander("Constructor results by round"):
        team_rows = analytics["team_sunday_trends"].loc[lambda frame: frame["team"] == team]
        table(team_rows, {
            "grand_prix": "Grand Prix", "team_q1_gap_pct": ("Q1 gap (%)", ".2f"),
            "team_gp_points": ("GP points", ".0f"), "team_sprint_points": ("Sprint points", ".0f"),
            "team_retirements": ("DNFs", ".0f"),
        }, f"{team} results")


def explorer() -> None:
    st.title("Season explorer")
    mode = selection("Explore by", ["Driver", "Constructor"], key="explorer_mode")
    if mode == "Driver":
        show_driver()
    else:
        show_constructor()


def data_and_methods() -> None:
    st.title("Data & methods")
    st.markdown(
        "The dataset joins official race, qualifying, grid, and Sprint results across all 23 Grands Prix. "
        "The Python and DuckDB pipeline reconciles every driver and constructor points total to the published standings."
    )
    stats(
        ("Season dataset", f"{len(entries)} rows", "One row per driver and weekend"),
        ("Grid coverage", f"{len(driver_names)} drivers", f"{len(team_names)} constructors"),
        ("Official Sprint results", "132 entries", "Across six weekends"),
    )
    st.header("How the rankings hold up")
    st.write("Each ranking was recalculated 23 times, leaving out a different Grand Prix each time.")
    audit = analytics["leave_one_gp_out_checks"].copy()
    audit["passes"] = audit["stays_first_runs"].astype(str) + " / " + audit["total_runs"].astype(str)
    audit["metric"] = audit["metric"].str.split(" (", n=1, regex=False).str[0].replace({
        "Team Q1 Pace Improvement": "Team Q1 improvement",
        "Driver Q1 Pace Improvement": "Driver Q1 improvement",
        "Driver Race Classification Consistency": "Race consistency",
        "Driver Q1 Pace Consistency": "Q1 consistency",
        "Team Sunday GP Points Improvement": "GP points improvement",
        "Team Sunday Median Finish Improvement": "GP finishing position improvement",
        "Driver Ground Gained": "Places gained",
        "Headline Teammate Q1 Turnaround": "Teammate turnaround",
    }).where(
        ~audit["metric"].str.contains("both-car", regex=False),
        "Team Q1 improvement (both cars)",
    )
    table(audit, {"metric": "Ranking", "leader": "Leader", "passes": "Times still first"}, "Leave-one-race-out ranking checks", compact=True)

    with st.expander("Coverage and race-status definitions"):
        st.write(
            "Five entries have no published qualifying row. Ten drivers earned a numeric classification after retiring. "
            "Fourteen pit-lane starts were identified from official grid notes. These cases are tracked separately from "
            "classified finishes and numbered grid starts."
        )
        unusual = entries.loc[entries["is_pit_lane_start"] | (entries["is_classified"] & entries["is_retirement"])]
        table(unusual, {
            "driver": "Driver", "grand_prix": "Grand Prix", "is_pit_lane_start": "Pit lane",
            "race_classification_raw": "Classification", "race_time_gap_or_status": "Status",
        }, "Pit-lane starts and classified retirements")
    with st.expander("Explore the SQL"):
        for file in sorted(SQL_DIR.glob("*.sql")):
            st.caption(file.name)
            st.code(file.read_text(encoding="utf-8"), language="sql")

    st.header("Downloads and sources")
    st.download_button("Season dataset (CSV)", RAW_CSV_PATH.read_bytes(), RAW_CSV_PATH.name, "text/csv", on_click="ignore")
    st.download_button(
        "Download offline report", lambda: render_html_report(analytics, modeling),
        "f1_2026_season_review.html", "text/html", on_click="ignore",
    )
    st.markdown(
        "[Official Formula 1 results](https://www.formula1.com/en/results/2026/races) · "
        "[Project source](https://github.com/EnmaSantos/f1-race-predictions/tree/main/season-review) · "
        "[Enmanuel’s portfolio](https://enmasantos.dev/)"
    )


sections = {
    "Overview": overview,
    "Pace": pace,
    "Championship": championship,
    "Consistency": consistency,
    "Teammates": teammates,
    "Model": predictions,
    "Explorer": explorer,
    "Data & methods": data_and_methods,
}
section_labels = {"Championship": "Points fight", "Data & methods": "Data"}
with st.container(key="dashboard_nav"):
    section = st.segmented_control(
        "Dashboard section", list(sections), default="Overview", required=True,
        format_func=lambda page: section_labels.get(page, page),
        label_visibility="collapsed", width="stretch", key="section",
    )
sections[section]()
