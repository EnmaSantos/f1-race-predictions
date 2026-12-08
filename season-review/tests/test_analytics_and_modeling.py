"""Tests for Theil-Sen slopes, coverage thresholds, LOO checks, and zero-leakage modeling."""

from __future__ import annotations

import duckdb
import numpy as np
import pytest

from src.analytics import build_qualifying_sessions, compute_theil_sen_10, run_analytics
from src.config import DUCKDB_PATH
from src.modeling import run_modeling_backtest


def test_theil_sen_10_sign_and_example() -> None:
    # Moving from 1.0% to 0.7% off the front in 10 rounds closes +0.3 percentage points
    rounds = np.array([1.0, 6.0, 11.0])
    gaps = np.array([1.0, 0.85, 0.7])
    closed = compute_theil_sen_10(rounds, gaps, negate=True)
    assert abs(closed - 0.3) < 1e-9


def test_analytics_thresholds_and_loo_stability() -> None:
    res = run_analytics()
    dq = res["driver_q1_improvement"]
    assert len(dq) == 25
    # Drivers with <15 comparable weekends must not be award-eligible
    short = dq[dq["driver"].isin(["Ryo Hirakawa", "Yuki Tsunoda", "Rafael Camara"])]
    assert bool((~short["eligible_award"]).all())

    # Ties displayed in consistency ranking (e.g., 4-way tie at race IQR 3.00)
    cons = res["driver_consistency"]
    tied_3 = cons[cons["race_pos_iqr"].round(4) == 3.0]
    assert len(tied_3) == 4
    assert tied_3["race_iqr_rank_with_ties"].nunique() == 1

    # LOO checks cover all 23 rounds
    loo = res["leave_one_gp_out_checks"]
    assert (loo["total_runs"] == 23).all()
    team_q1_row = loo[loo["metric"].str.startswith("Team Q1 Pace Improvement (pp/10")].iloc[0]
    assert team_q1_row["leader"] == "Aston Martin"
    assert int(team_q1_row["stays_first_runs"]) == 23


def test_qualifying_sessions_use_their_own_timed_rounds() -> None:
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        driver_rounds = con.sql("SELECT * FROM v_driver_weekend_clean").df()
        teammate_rounds = con.sql("SELECT * FROM v_driver_vs_teammate").df()
    sessions = build_qualifying_sessions(driver_rounds, teammate_rounds)
    expected = {
        "Q1": (11, 22, 11, "Aston Martin", "Fernando Alonso", 23, 0.265900),
        "Q2": (9, 16, 7, "Red Bull Racing", "Liam Lawson", 22, 0.317526),
        "Q3": (5, 9, 4, "Racing Bulls", "Isack Hadjar", 22, 0.064140),
    }
    for session, (n_teams, n_drivers, n_pairs, team, driver, n_mercedes, gain) in expected.items():
        result = sessions[session]
        assert result["teams"]["eligible"].sum() == n_teams
        assert result["drivers"]["eligible"].sum() == n_drivers
        assert result["pairs"]["eligible"].sum() == n_pairs
        assert result["teams"].iloc[0]["team"] == team
        assert result["drivers"].iloc[0]["driver"] == driver
        mercedes = result["pairs"].set_index("team").loc["Mercedes"]
        assert mercedes["n_rounds"] == n_mercedes
        assert mercedes["gap_closed_pp10"] == pytest.approx(gain, abs=1e-6)

    q3 = sessions["Q3"]["teams"].set_index("team")
    assert q3.loc["Red Bull Racing", "gap_closed_pp10"] == pytest.approx(0.244010, abs=1e-6)
    assert q3.loc["Williams", "n_rounds"] == 2
    assert not q3.loc["Williams", "eligible"]
    assert q3["rank"].isna().sum() == 6
    assert q3.loc["Cadillac", "n_rounds"] == 0


def test_chronological_modeling_no_leakage_and_brier() -> None:
    mod = run_modeling_backtest()
    preds = mod["predictions"]
    eval_df = mod["weekend_eval"]
    summary = mod["summary"]

    # 15 test weekends (Rounds 9-23) * 22 entrants = 330 predictions
    assert len(eval_df) == 15
    assert list(eval_df["round_num"]) == list(range(9, 24))
    assert len(preds) == 330
    assert (preds["train_rounds_max"] < preds["round_num"]).all()

    # Predictions must lie in (0, 1) and form beats grid-only baseline
    assert bool(preds["prob_top10_grid_only"].between(0.0, 1.0).all())
    assert bool(preds["prob_top10_grid_plus_form"].between(0.0, 1.0).all())
    assert summary["mean_brier_grid_plus_form"] < summary["mean_brier_grid_only"]
    assert summary["weekends_form_improved"] == 12
