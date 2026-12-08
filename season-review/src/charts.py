"""Shared Plotly figure builders used by both the HTML report and Streamlit app."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import TEAM_COLORS, TOTAL_ROUNDS


def base_layout(title: str, height: int = 420, yaxis_title: str = "", xaxis_title: str = "") -> dict[str, Any]:
    """Shared clean editorial Plotly layout."""
    return {
        "title": {"text": title, "font": {"size": 15, "color": "#0f172a"}, "x": 0.01},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#f8fafc",
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", "size": 12, "color": "#1e293b"},
        "height": height,
        "margin": {"l": 56, "r": 24, "t": 52, "b": 48},
        "xaxis": {"title": xaxis_title, "gridcolor": "#e2e8f0", "zeroline": False},
        "yaxis": {"title": yaxis_title, "gridcolor": "#e2e8f0", "zerolinecolor": "#cbd5e1"},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        "hovermode": "closest",
    }


def team_color(team: str) -> str:
    return TEAM_COLORS.get(team, "#475569")


def build_team_pace_figure(
    team_rounds: pd.DataFrame,
    trends: pd.DataFrame,
    session: str,
    *,
    visible_teams: set[str] | None = None,
) -> go.Figure:
    """Show each timed team-weekend and the fitted trend for eligible teams."""
    fig = go.Figure()
    for trend in trends.itertuples(index=False):
        team = trend.team
        rounds = team_rounds.loc[team_rounds["team"] == team].dropna(subset=["gap_pct"]).sort_values("round_num")
        if rounds.empty:
            continue

        color = team_color(team)
        visible = True if visible_teams is None or team in visible_teams else "legendonly"
        fig.add_scatter(
            x=rounds["round_num"], y=rounds["gap_pct"], mode="markers", name=team,
            legendgroup=team, showlegend=not trend.eligible, visible=visible,
            marker={"color": color, "size": 6, "opacity": 0.58},
            customdata=rounds["grand_prix"],
            hovertemplate=f"<b>{team}</b><br>R%{{x}} %{{customdata}}<br>{session} gap: %{{y:.2f}}%<extra></extra>",
        )
        if trend.eligible:
            slope = -trend.gap_closed_pp10 / 10
            intercept = rounds["gap_pct"].median() - slope * rounds["round_num"].median()
            limits = [rounds["round_num"].iloc[0], rounds["round_num"].iloc[-1]]
            fig.add_scatter(
                x=limits, y=[intercept + slope * num for num in limits], mode="lines",
                name=team, legendgroup=team, visible=visible, line={"color": color, "width": 2.7},
                hovertemplate=f"<b>{team}</b><br>Trend: {trend.gap_closed_pp10:+.3f} pp / 10 rounds<extra></extra>",
            )

    fig.update_layout(**base_layout(f"{session} Gap to the Fastest Lap by Round", 420, f"{session} gap (%)", "Round"))
    fig.update_xaxes(range=[0.5, TOTAL_ROUNDS + 0.5], dtick=4, tick0=1)
    return fig


def build_driver_pace_figure(
    driver_trends: pd.DataFrame, pair_trends: pd.DataFrame, session: str, *, show_labels: bool = False
) -> go.Figure:
    """Compare each eligible driver against the field and their longest timed pairing."""
    paired = pair_trends[["driver", "teammate", "gap_closed_pp10", "n_rounds"]].rename(
        columns={"gap_closed_pp10": "gain_on_teammate", "n_rounds": "pair_rounds"}
    )
    reverse = paired.rename(columns={"driver": "teammate", "teammate": "driver"}).assign(
        gain_on_teammate=-paired["gain_on_teammate"]
    )
    opponent = (
        pd.concat([paired, reverse]).dropna(subset=["gain_on_teammate"])
        .sort_values(["pair_rounds", "teammate"], ascending=[False, True]).drop_duplicates("driver")
    )
    drivers = driver_trends.loc[driver_trends["eligible"]].merge(opponent, on="driver")
    fig = go.Figure()
    for team, group in drivers.groupby("latest_team"):
        fig.add_scatter(
            x=group["gap_closed_pp10"], y=group["gain_on_teammate"],
            mode="markers+text" if show_labels else "markers", name=team, showlegend=show_labels,
            text=group["driver_code"], textposition="top center",
            marker={"color": team_color(team), "size": 10, "line": {"width": 1, "color": "#0f172a"}},
            customdata=group[["driver", "teammate", "n_rounds", "pair_rounds"]].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b> vs %{customdata[1]}"
                "<br>Field gain: %{x:+.3f} pp / 10 (%{customdata[2]} rounds)"
                "<br>Teammate gain: %{y:+.3f} pp / 10 (%{customdata[3]} rounds)<extra></extra>"
            ),
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(**base_layout(f"{session} Gains Against the Field and Teammate", 420, "Teammate gain (pp)", "Field gain (pp)"))
    return fig


def build_sunday_comparison_figure(team_sunday: pd.DataFrame, team_trends: pd.DataFrame, session: str) -> go.Figure:
    """Show race scoring alongside the selected qualifying segment."""
    fig_sun = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=(
            "Grand Prix points",
            "Grand Prix finishing position",
            "Qualifying pace vs. race points",
        ),
        vertical_spacing=0.12,
    )
    for team in ["Mercedes", "Ferrari", "Red Bull Racing", "McLaren", "Racing Bulls", "Aston Martin"]:
        sub = team_sunday[team_sunday["team"] == team].sort_values("round_num")
        fig_sun.add_trace(
            go.Scatter(
                x=sub["round_num"],
                y=sub["trailing5_gp_points_mean"],
                mode="lines+markers",
                name=team,
                legendgroup=team,
                line={"color": team_color(team), "width": 2.3},
                marker={"size": 4},
            ),
            row=1,
            col=1,
        )
        fig_sun.add_trace(
            go.Scatter(
                x=sub["round_num"],
                y=sub["trailing5_median_pos_mean"],
                mode="lines+markers",
                name=team,
                legendgroup=team,
                showlegend=False,
                line={"color": team_color(team), "width": 2.3},
                marker={"size": 4},
            ),
            row=2,
            col=1,
        )
    for r in team_trends.itertuples(index=False):
        fig_sun.add_trace(
            go.Scatter(
                x=[r.gap_closed_pp10],
                y=[r.gp_pts_gain_10],
                mode="markers",
                showlegend=False,
                marker={"color": team_color(r.team), "size": 10},
                hovertemplate=f"<b>{r.team}</b><br>{session} gain: %{{x:+.3f}} pp/10<br>GP pts slope: %{{y:+.2f}} pts/10<extra></extra>",
            ),
            row=3,
            col=1,
        )
    fig_sun.add_hline(y=0, line_dash="dash", line_color="#94a3b8", row=3, col=1)
    fig_sun.add_vline(x=0, line_dash="dash", line_color="#94a3b8", row=3, col=1)
    fig_sun.update_layout(**base_layout("Grand Prix Results and Qualifying Pace", 740))
    fig_sun.update_xaxes(title_text="Round", dtick=4, row=1, col=1)
    fig_sun.update_yaxes(title_text="Mean points", row=1, col=1)
    fig_sun.update_xaxes(title_text="Round", dtick=4, row=2, col=1)
    fig_sun.update_yaxes(title_text="Mean finish", autorange="reversed", row=2, col=1)
    fig_sun.update_xaxes(title_text=f"{session} gain (pp / 10 rounds)", row=3, col=1)
    fig_sun.update_yaxes(title_text="GP points gain / 10 rounds", row=3, col=1)
    return fig_sun



def build_all_season_figures(
    analytics: dict[str, Any],
    modeling: dict[str, Any],
) -> dict[str, go.Figure]:
    """Build all season-review Plotly Figures shared across HTML and Streamlit."""
    figs: dict[str, go.Figure] = {}

    # 1. Constructor cumulative points progression
    team_cum = analytics["team_cumulative_by_round"]
    c_standings = analytics["constructor_standings"]
    fig_cum = go.Figure()
    for team in c_standings["team"]:
        sub = team_cum[team_cum["team"] == team].sort_values("round_num")
        fig_cum.add_trace(
            go.Scatter(
                x=sub["round_num"],
                y=sub["cum_total_points"],
                mode="lines+markers",
                name=team,
                line={"color": team_color(team), "width": 2.6 if team in ("Mercedes", "Ferrari", "Red Bull Racing", "McLaren") else 1.7},
                marker={"size": 5},
                customdata=np.stack([sub["grand_prix"], sub["team_gp_points"], sub["team_sprint_points"]], axis=-1),
                hovertemplate="<b>%{fullData.name}</b><br>R%{x} %{customdata[0]}<br>Cumulative: %{y:.0f} pts<br>GP: %{customdata[1]:.0f} | Sprint: %{customdata[2]:.0f}<extra></extra>",
            )
        )
    fig_cum.update_layout(**base_layout("Constructors' Cumulative Points Across 2026 (GP + Sprint)", 440, "Cumulative Points", "Round"))
    fig_cum.update_xaxes(dtick=2)
    figs["constructor_cumulative"] = fig_cum

    # 2. Constructor GP vs Sprint points breakdown
    fig_split = go.Figure()
    fig_split.add_trace(
        go.Bar(
            y=c_standings["team"][::-1],
            x=c_standings["gp_points"][::-1],
            name="Grand Prix Points",
            orientation="h",
            marker_color="#1d4ed8",
        )
    )
    fig_split.add_trace(
        go.Bar(
            y=c_standings["team"][::-1],
            x=c_standings["sprint_points"][::-1],
            name="Sprint Points (6 weekends)",
            orientation="h",
            marker_color="#f59e0b",
        )
    )
    fig_split.update_layout(**base_layout("Constructor Points Split: Sunday GP vs Sprint", 390, "", "Total Points"))
    fig_split.update_layout(barmode="stack")
    figs["constructor_split"] = fig_split

    team_sunday = analytics["team_sunday_trends"]
    team_q1 = analytics["team_q1_improvement"].rename(
        columns={"q1_closed_pp10": "gap_closed_pp10", "eligible_award": "eligible"}
    )
    figs["team_q1_trend"] = build_team_pace_figure(
        team_sunday.rename(columns={"team_q1_gap_pct": "gap_pct"}), team_q1, "Q1",
        visible_teams={"Aston Martin", "Red Bull Racing", "McLaren", "Mercedes", "Ferrari", "Williams"},
    )
    driver_q1 = analytics["driver_q1_improvement"].rename(
        columns={"q1_closed_pp10": "gap_closed_pp10", "eligible_award": "eligible", "n_q1_valid": "n_rounds"}
    )
    pairs = analytics["teammate_q1_trends"].rename(columns={
        "driver_a": "driver", "driver_b": "teammate",
        "driver_a_gain_on_b_pp10": "gap_closed_pp10", "comparable_q1_rounds": "n_rounds",
    })
    figs["driver_vs_teammate_gain"] = build_driver_pace_figure(driver_q1, pairs, "Q1", show_labels=True)

    # 5. Driver Consistency Matrix
    cons = analytics["driver_consistency"]
    cons_elig = cons[cons["eligible_race_consistency"] & cons["eligible_q1_consistency"]].copy()
    fig_cons = go.Figure()
    fig_cons.add_trace(
        go.Scatter(
            x=cons_elig["race_pos_iqr"],
            y=cons_elig["q1_gap_iqr"],
            mode="markers+text",
            text=cons_elig["driver"].apply(lambda d: d.split()[-1]),
            textposition="top center",
            marker={
                "size": np.clip(cons_elig["n_classified"] * 0.85, 8, 22),
                "color": cons_elig["n_retirements"],
                "colorscale": "YlOrRd",
                "showscale": True,
                "colorbar": {"title": "DNFs"},
                "line": {"width": 1, "color": "#0f172a"},
            },
            customdata=np.stack([cons_elig["driver"], cons_elig["race_pos_median"], cons_elig["n_classified"], cons_elig["starts"], cons_elig["n_retirements"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>Race Pos IQR: %{x:.2f} (Med P%{customdata[1]:.1f})<br>Q1 Gap IQR: %{y:.3f} pp<br>Classified: %{customdata[2]} / Starts: %{customdata[3]} / DNFs: %{customdata[4]}<extra></extra>",
        )
    )
    fig_cons.update_layout(**base_layout("Consistency Matrix: Race Finish IQR vs Q1 Pace IQR (Lower-Left = Steadiest)", 450, "Q1 gap IQR (pp)", "Finish IQR (places)"))
    figs["consistency_matrix"] = fig_cons

    figs["team_sunday_comparison"] = build_sunday_comparison_figure(team_sunday, team_q1, "Q1")

    # 7. Ground Gained by Starting Band
    bands = analytics["ground_gained_by_band"]
    ground_elig = analytics["driver_ground_gained"]
    elig_drivers = ground_elig[ground_elig["eligible_gain_ranking"]]["driver"].tolist()
    band_sub = bands[bands["driver"].isin(elig_drivers)].copy()
    band_colors = {"P1-P5": "#1d4ed8", "P6-P10": "#0ea5e9", "P11-P15": "#f59e0b", "P16-P22": "#10b981"}
    fig_band = go.Figure()
    for b, color in band_colors.items():
        sub = band_sub[band_sub["starting_band"] == b].set_index("driver").reindex(elig_drivers).reset_index()
        fig_band.add_trace(
            go.Bar(
                x=sub["driver"],
                y=sub["median_places_gained"],
                name=b,
                marker_color=color,
                customdata=sub["eligible_starts"],
                hovertemplate=f"<b>%{{x}}</b> ({b})<br>Median Gain: %{{y:+.1f}} pos<br>Eligible Starts: %{{customdata:.0f}}<extra></extra>",
            )
        )
    fig_band.update_layout(**base_layout("Median Places Gained by Starting Band (Grid - Numeric Race Classification)", 440, "Median Places Gained", ""))
    fig_band.update_layout(barmode="group")
    fig_band.update_xaxes(tickangle=-35)
    figs["ground_gained_bands"] = fig_band

    # 8. Highlight 1: Closest Constructors' Fight
    rb = analytics["constructors_fight_rb_mclaren"]
    fig_h1 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.62, 0.38],
        subplot_titles=("Red Bull’s cumulative lead", "Weekend points swing"),
    )
    fig_h1.add_trace(
        go.Scatter(
            x=rb["round_num"],
            y=rb["rb_cum_lead"],
            mode="lines+markers",
            name="Red Bull lead", showlegend=False,
            line={"color": "#1E3A8A", "width": 3},
            marker={"size": 7, "color": np.where(rb["rb_cum_lead"] >= 0, "#1E3A8A", "#FF8000")},
            fill="tozeroy",
            fillcolor="rgba(30, 58, 138, 0.10)",
            customdata=np.stack([rb["grand_prix"], rb["rb_cum_total_pts"], rb["mclaren_cum_total_pts"]], axis=-1),
            hovertemplate="<b>R%{x} %{customdata[0]}</b><br>RB Lead: %{y:+.0f} pts<br>Red Bull: %{customdata[1]:.0f} | McLaren: %{customdata[2]:.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_h1.add_hline(y=0, line_color="#0f172a", line_width=1.5, row=1, col=1)
    fig_h1.add_trace(
        go.Bar(x=rb["round_num"], y=rb["gp_swing_rb_minus_mcl"], name="Grand Prix", marker_color="#1E3A8A"),
        row=2,
        col=1,
    )
    fig_h1.add_trace(
        go.Bar(x=rb["round_num"], y=rb["sprint_swing_rb_minus_mcl"], name="Sprint", marker_color="#FF8000"),
        row=2,
        col=1,
    )
    fig_h1.update_layout(**base_layout("Highlight 1: The 485-484 Red Bull vs McLaren Battle", 560))
    fig_h1.update_layout(barmode="relative")
    fig_h1.update_xaxes(title_text="Round", dtick=1, row=2, col=1)
    fig_h1.update_yaxes(title_text="Points lead", row=1, col=1)
    fig_h1.update_yaxes(title_text="Points swing", row=2, col=1)
    figs["highlight_constructors_fight"] = fig_h1

    # 9. Highlight 2: Best 5-GP Stretches
    streaks = analytics["best_5gp_stretches"]
    st_drv = streaks[streaks["entity_type"] == "Driver"].sort_values("window_5gp_points", ascending=False).head(10)
    st_team = streaks[streaks["entity_type"] == "Constructor"].sort_values("window_5gp_points", ascending=False)
    fig_h2 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Top 10 Drivers: Best 5-GP Rate vs Season Avg", "Constructors: Best 5-GP Rate vs Season Avg"),
        horizontal_spacing=0.14,
    )
    fig_h2.add_trace(go.Bar(y=st_drv["entity"][::-1], x=st_drv["season_gp_avg"][::-1], name="Season Avg GP pts/race", orientation="h", marker_color="#94a3b8"), row=1, col=1)
    fig_h2.add_trace(
        go.Bar(
            y=st_drv["entity"][::-1],
            x=st_drv["window_5gp_avg"][::-1],
            name="Peak 5-GP Avg pts/race",
            orientation="h",
            marker_color="#1d4ed8",
            customdata=np.stack([st_drv["start_grand_prix"][::-1], st_drv["end_grand_prix"][::-1], st_drv["window_5gp_points"][::-1]], axis=-1),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]} to %{customdata[1]}<br>5-GP Total: %{customdata[2]:.0f} pts (%{x:.1f}/race)<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_h2.add_trace(go.Bar(y=st_team["entity"][::-1], x=st_team["season_gp_avg"][::-1], name="Season Avg", showlegend=False, orientation="h", marker_color="#94a3b8"), row=1, col=2)
    fig_h2.add_trace(
        go.Bar(
            y=st_team["entity"][::-1],
            x=st_team["window_5gp_avg"][::-1],
            name="Peak 5-GP Avg",
            showlegend=False,
            orientation="h",
            marker_color="#f59e0b",
            customdata=np.stack([st_team["start_grand_prix"][::-1], st_team["end_grand_prix"][::-1], st_team["window_5gp_points"][::-1]], axis=-1),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]} to %{customdata[1]}<br>5-GP Total: %{customdata[2]:.0f} pts (%{x:.1f}/race)<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig_h2.update_layout(**base_layout("Highlight 2: Peak Five-Race Scoring Stretches (GP Points Only)", 440))
    fig_h2.update_layout(barmode="group")
    fig_h2.update_xaxes(title_text="GP Points / Race", row=1, col=1)
    fig_h2.update_xaxes(title_text="GP Points / Race", row=1, col=2)
    figs["highlight_best_5gp"] = fig_h2

    # 10. Highlight 3: Missed Top-10 Grid Opportunities
    msum = analytics["driver_top10_opportunity_summary"]
    msum_nonzero = msum[msum["missed_points_count"] > 0].sort_values("missed_points_count", ascending=True)
    fig_h3 = go.Figure()
    fig_h3.add_trace(go.Bar(y=msum_nonzero["driver"], x=msum_nonzero["classified_no_points"], name="Classified outside points", orientation="h", marker_color="#64748b"))
    fig_h3.add_trace(go.Bar(y=msum_nonzero["driver"], x=msum_nonzero["retirements_from_top10"], name="Retirement (DNF)", orientation="h", marker_color="#dc2626"))
    fig_h3.add_trace(go.Bar(y=msum_nonzero["driver"], x=msum_nonzero["nonstarts_from_top10"], name="Non-start (DNS)", orientation="h", marker_color="#f59e0b"))
    fig_h3.update_layout(**base_layout("Highlight 3: Top-10 Grid Starts Ending Outside Points (By Outcome Type)", 470, "", "Missed Points Starts"))
    fig_h3.update_layout(barmode="stack")
    figs["highlight_missed_t10"] = fig_h3

    # 11. Highlight 4: Teammate Turnarounds & Seat Changes
    tm_series = analytics["teammate_turnaround_series"]
    fig_h4 = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Mercedes: Russell - Antonelli Q1 Gap (%)",
            "McLaren: Norris - Piastri Q1 Gap (%)",
            "Red Bull: Hadjar & Lawson vs Verstappen (%)",
            "Haas: Ocon/Hirakawa/Camara vs Bearman (%)",
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.08,
    )
    for team, drv, tm, r_i, c_i, col in [
        ("Mercedes", "George Russell", "Kimi Antonelli", 1, 1, "#00A19B"),
        ("McLaren", "Lando Norris", "Oscar Piastri", 1, 2, "#FF8000"),
        ("Red Bull Racing", "Isack Hadjar", "Max Verstappen", 2, 1, "#1E3A8A"),
        ("Red Bull Racing", "Liam Lawson", "Max Verstappen", 2, 1, "#4F46E5"),
        ("Haas F1 Team", "Esteban Ocon", "Oliver Bearman", 2, 2, "#6B7280"),
        ("Haas F1 Team", "Ryo Hirakawa", "Oliver Bearman", 2, 2, "#0ea5e9"),
        ("Haas F1 Team", "Rafael Camara", "Oliver Bearman", 2, 2, "#dc2626"),
    ]:
        sub = tm_series[(tm_series["team"] == team) & (tm_series["driver"] == drv) & (tm_series["teammate"] == tm)].sort_values("round_num")
        fig_h4.add_trace(
            go.Scatter(
                x=sub["round_num"],
                y=sub["q1_gap_diff_vs_teammate"],
                mode="lines+markers",
                name=f"{drv.split()[-1]} vs {tm.split()[-1]} (n={len(sub)})",
                line={"color": col, "width": 2},
                marker={"size": 6},
                customdata=sub["grand_prix"],
                hovertemplate=f"<b>{drv} vs {tm}</b><br>R%{{x}} %{{customdata}}<br>Q1 Diff: %{{y:+.3f}} pp (<0 = {drv.split()[-1]} faster)<extra></extra>",
            ),
            row=r_i,
            col=c_i,
        )
    for r_i in (1, 2):
        for c_i in (1, 2):
            fig_h4.add_hline(y=0, line_dash="dash", line_color="#94a3b8", row=r_i, col=c_i)
    fig_h4.add_vrect(x0=11.5, x1=14.5, fillcolor="#fef3c7", opacity=0.45, line_width=0, annotation_text="Hadjar out / Lawson sub", row=2, col=1)
    fig_h4.add_vline(x=18.5, line_dash="dot", line_color="#475569", annotation_text="Ocon exit", row=2, col=2)
    fig_h4.update_layout(**base_layout("Highlight 4: Intra-Team Q1 Pace Swings & Seat Changes (<0 = Listed Driver Faster)", 560))
    figs["highlight_teammate_turnaround"] = fig_h4

    # 12. Modeling Backtest
    meval = modeling["weekend_eval"]
    fig_mod = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.58, 0.42],
        subplot_titles=("Forecast error", "Change with recent form"),
    )
    fig_mod.add_trace(go.Scatter(x=meval["round_num"], y=meval["brier_grid_only"], mode="lines+markers", name="Grid only", line={"color": "#64748b", "width": 2.4}), row=1, col=1)
    fig_mod.add_trace(go.Scatter(x=meval["round_num"], y=meval["brier_grid_plus_form"], mode="lines+markers", name="Grid + form", line={"color": "#1d4ed8", "width": 2.8}), row=1, col=1)
    fig_mod.add_trace(
        go.Bar(
            x=meval["round_num"],
            y=meval["brier_diff_form_minus_grid"],
            name="Brier change", showlegend=False,
            marker_color=np.where(meval["brier_diff_form_minus_grid"] < 0, "#10b981", "#dc2626"),
            customdata=meval["grand_prix"],
            hovertemplate="<b>R%{x} %{customdata}</b><br>Diff: %{y:+.4f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig_mod.add_hline(y=0, line_color="#0f172a", line_width=1.2, row=2, col=1)
    fig_mod.update_layout(**base_layout("Prediction Error Across Rounds 9–23", 520))
    fig_mod.update_xaxes(title_text="Round", tick0=9, dtick=3, row=2, col=1)
    fig_mod.update_yaxes(title_text="Brier Score", row=1, col=1)
    fig_mod.update_yaxes(title_text="Brier Delta", row=2, col=1)
    figs["modeling_brier"] = fig_mod

    return figs


def build_driver_explorer_figure(clean_df: pd.DataFrame, driver: str, compare_mode: str = "AUTO") -> go.Figure:
    """Build synchronized 3-panel Driver Explorer Plotly figure for Streamlit."""
    rows = clean_df[clean_df["driver"] == driver].sort_values("round_num")
    latest_team = str(rows["team"].iloc[-1])
    col = team_color(latest_team)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.36, 0.38, 0.26],
        subplot_titles=("Qualifying pace", "Grid and result", "Weekend points"),
    )
    fig.add_trace(
        go.Scatter(x=rows["round_num"], y=rows["q1_gap_pct"], mode="lines+markers", name="Driver Q1", line={"color": col, "width": 2.5}, marker={"size": 7}),
        row=1,
        col=1,
    )

    if compare_mode != "NONE":
        if compare_mode == "AUTO":
            cmp_rows = []
            for r in rows.itertuples(index=False):
                m = clean_df[(clean_df["round_num"] == r.round_num) & (clean_df["team"] == r.team) & (clean_df["driver"] != driver)]
                cmp_rows.append(float(m["q1_gap_pct"].iloc[0]) if not m.empty and pd.notna(m["q1_gap_pct"].iloc[0]) else np.nan)
            cmp_label = "Teammate Q1"
        else:
            cmp_map = clean_df[clean_df["driver"] == compare_mode].set_index("round_num")["q1_gap_pct"].to_dict()
            cmp_rows = [float(cmp_map[r]) if r in cmp_map and pd.notna(cmp_map[r]) else np.nan for r in rows["round_num"]]
            cmp_label = "Comparison Q1"
        fig.add_trace(
            go.Scatter(x=rows["round_num"], y=cmp_rows, mode="lines+markers", name=cmp_label, line={"color": "#f59e0b", "width": 2, "dash": "dash"}, marker={"size": 5}),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=rows["round_num"],
            y=rows["grid_position_num"],
            mode="lines+markers",
            name="Grid",
            line={"color": "#94a3b8", "dash": "dot", "width": 1.8},
            marker={"size": 7, "symbol": ["diamond" if p else "circle" for p in rows["is_pit_lane_start"]]},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=rows["round_num"],
            y=rows["race_classification_num"],
            mode="lines+markers",
            name="Finish",
            line={"color": col, "width": 2.5},
            marker={"size": 7},
        ),
        row=2,
        col=1,
    )
    dnf_rows = rows[rows["is_retirement"] | rows["is_dns"]]
    if not dnf_rows.empty:
        fig.add_trace(
            go.Scatter(
                x=dnf_rows["round_num"],
                y=dnf_rows["race_classification_num"].astype(float).fillna(21.5),
                mode="markers",
                name="DNF / DNS",
                marker={"color": "#dc2626", "size": 10, "symbol": "x"},
                text=[f"{r.grand_prix}: {r.race_time_gap_or_status} (P{r.race_classification_raw})" for r in dnf_rows.itertuples(index=False)],
                hovertemplate="%{text}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig.add_trace(go.Bar(x=rows["round_num"], y=rows["race_points_num"], name="GP", marker_color=col, opacity=0.85), row=3, col=1)
    fig.add_trace(go.Bar(x=rows["round_num"], y=rows["sprint_points_num"].fillna(0.0), name="Sprint", marker_color="#f59e0b"), row=3, col=1)

    fig.update_layout(**base_layout(f"{driver} — 2026 Season Timeline", 640))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Q1 Gap %", row=1, col=1)
    fig.update_yaxes(title_text="Position", autorange="reversed", dtick=5, row=2, col=1)
    fig.update_yaxes(title_text="Points", row=3, col=1)
    fig.update_xaxes(title_text="Round", dtick=1, row=3, col=1)
    return fig


def build_team_explorer_figure(team_df: pd.DataFrame, team: str) -> go.Figure:
    """Build Constructor Explorer Plotly figure for Streamlit."""
    sub = team_df[team_df["team"] == team].sort_values("round_num")
    col = team_color(team)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Qualifying pace", "Grand Prix points"),
    )
    fig.add_trace(go.Scatter(x=sub["round_num"], y=sub["team_q1_gap_pct"], mode="lines+markers", name="Q1 gap", line={"color": col, "width": 2.5}), row=1, col=1)
    fig.add_trace(go.Bar(x=sub["round_num"], y=sub["team_gp_points"], name="GP Points", marker_color=col, opacity=0.75), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub["round_num"], y=sub["trailing5_gp_points_mean"], mode="lines", name="5-race mean", line={"color": "#0f172a", "width": 2.2}), row=2, col=1)
    fig.update_layout(**base_layout(f"{team} — Qualifying Pace & Sunday Scoring", 520))
    fig.update_yaxes(title_text="Team Q1 %", row=1, col=1)
    fig.update_yaxes(title_text="GP Points", row=2, col=1)
    fig.update_xaxes(title_text="Round", dtick=1, row=2, col=1)
    return fig
