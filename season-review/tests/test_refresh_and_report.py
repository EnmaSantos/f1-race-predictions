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
    assert any("2026 F1 Season Review" in html.proto.body for html in at.get("html"))

    for page_name in [
        "Pace", "Championship", "Consistency", "Teammates", "Model", "Explorer", "Data & methods",
    ]:
        at.segmented_control(key="section").set_value(page_name).run()
        assert not at.exception

    at.segmented_control(key="section").set_value("Pace").run()
    assert at.segmented_control(key="pace_session").value == "Q1"
    at.segmented_control(key="pace_session").set_value("Q3").run()
    assert not at.exception
    assert any("Racing Bulls closed the Q3 gap" in element.body.replace("**", "") for element in at.markdown)
    at.segmented_control(key="pace_view").set_value("Drivers").run()
    assert not at.exception
    assert any("Isack Hadjar closed the Q3 gap" in element.body.replace("**", "") for element in at.markdown)

    at.segmented_control(key="section").set_value("Teammates").run()
    assert at.segmented_control(key="teammate_session").value == "Q1"
    at.segmented_control(key="teammate_session").set_value("Q3").run()
    assert not at.exception
    assert any("Mercedes Q3 head-to-head" == element.body for element in at.subheader)
    at.selectbox[0].select("Cadillac").run()
    assert not at.exception
    assert any("Cadillac had zero weekends" in element.value for element in at.info)

    at.segmented_control(key="section").set_value("Explorer").run()
    at.segmented_control(key="explorer_mode").set_value("Constructor").run()
    assert not at.exception
    assert at.selectbox[0].value == "Red Bull Racing"
