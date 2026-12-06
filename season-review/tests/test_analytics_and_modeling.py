"""Tests for Theil-Sen slopes, coverage thresholds, LOO checks, and zero-leakage modeling."""

from __future__ import annotations

import numpy as np

from src.analytics import compute_theil_sen_10, run_analytics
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
