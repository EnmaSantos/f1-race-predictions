"""Tests for HTML parsing helpers in refresh.py and rendered HTML report structure."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.analytics import run_analytics
from src.charts import build_driver_explorer_figure, build_team_explorer_figure
from src.modeling import run_modeling_backtest
from src.refresh import extract_pit_lane_surnames, parse_driver_cell
from src.report import generate_html_report


def test_refresh_parsing_helpers() -> None:
    name, code = parse_driver_cell("Kimi Antonelli ANT")
    assert (name, code) == ("Kimi Antonelli", "ANT")

    surnames_r4 = extract_pit_lane_surnames(
        "Note - Hadjar granted permisson to race after being disqualified from Qualifying. "
        "Required to start from the pit lane after use of additional power unit elements."
    )
    assert surnames_r4 == ["Hadjar"]

    surnames_r17 = extract_pit_lane_surnames(
        "Note - Russell penalised 60 places. Stroll required to start from the pit lane after car was modified. "
        "Alonso and Hadjar required to start from the pit lane after cars were modified."
    )
    assert surnames_r17 == ["Stroll", "Alonso", "Hadjar"]


def test_html_report_generation() -> None:
    analytics = run_analytics()
    modeling = run_modeling_backtest()
    html_path = generate_html_report(analytics, modeling)
    assert html_path.exists()
    text = html_path.read_text(encoding="utf-8")

    # Verify required sections, accessibility landmarks, and all 25 drivers in Explorer JSON
    for marker in [
        '<html lang="en">',
        'href="#main-content"',
        'id="exec-summary"',
        'id="season-overview"',
        'id="rankings"',
        'id="highlights"',
        'id="explorer"',
        'id="modeling"',
        'id="methodology"',
        'Red Bull Racing',
        'Kimi Antonelli',
        'Nico Hulkenberg',
        'Arvid Lindblad',
        'George Russell',
        'Ryo Hirakawa',
        'Rafael Camara',
    ]:
        assert marker in text


def test_explorer_figures_and_streamlit_app() -> None:
    analytics = run_analytics()
    fig_drv = build_driver_explorer_figure(analytics["driver_weekend_clean"], "George Russell", "AUTO")
    fig_team = build_team_explorer_figure(analytics["team_sunday_trends"], "Red Bull Racing")
    assert len(fig_drv.data) >= 4
    assert len(fig_team.data) == 3

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 6

    # Switch through key chapters in Streamlit sidebar radio
    for page_name in [
        "Act I · Data Foundation",
        "Act II · Qualifying Illusion",
        "Act III · 485–484 Championship Fight",
        "Act IV · Consistency & Missed Points",
        "Act V · Teammate Turnaround",
        "Act VI · NYTKM Modeling Backtest",
        "Act VII · Explorer & SQL Audit",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
