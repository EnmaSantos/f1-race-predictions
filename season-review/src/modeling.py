"""Chronological top-10 predictive modeling backtest (Rounds 9-23)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DUCKDB_PATH,
    MODEL_INITIAL_TRAIN_ROUNDS,
    MODEL_ROLLING_WINDOW,
    PROCESSED_DATA_DIR,
    TOTAL_ROUNDS,
)


def _build_chronological_features(driver_df: pd.DataFrame, team_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-race rolling 3-GP features (< current round)."""
    df = driver_df.sort_values(["round_num", "grid_position_num"]).copy()
    df["actual_top10"] = df["is_top10_finish"].astype(int)

    prior_t10_rates: list[float] = []
    prior_team_q1_gaps: list[float] = []
    prior_driver_counts: list[int] = []

    for row in df.itertuples(index=False):
        rnd = int(row.round_num)
        d_hist = (
            df[(df["driver"] == row.driver) & (df["round_num"] < rnd)]
            .sort_values("round_num")
            .tail(MODEL_ROLLING_WINDOW)
        )
        t_hist = (
            team_df[(team_df["team"] == row.team) & (team_df["round_num"] < rnd)]
            .sort_values("round_num")
            .tail(MODEL_ROLLING_WINDOW)
        )
        prior_driver_counts.append(int(len(d_hist)))
        prior_t10_rates.append(float(d_hist["actual_top10"].mean()) if not d_hist.empty else np.nan)
        q1_vals = t_hist["team_q1_gap_pct"].dropna()
        prior_team_q1_gaps.append(float(q1_vals.mean()) if not q1_vals.empty else np.nan)

    df["prior3_driver_entries"] = prior_driver_counts
    df["prior3_driver_top10_rate"] = prior_t10_rates
    df["prior3_team_q1_gap_pct"] = prior_team_q1_gaps
    return df


def _make_logistic_pipeline() -> Pipeline:
    """Create preprocessing + L2 logistic regression pipeline fitted per training window."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000)),
        ]
    )


def run_modeling_backtest(
    db_path: Path = DUCKDB_PATH,
    out_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Run chronological expanding-window backtest from Round 9 through Round 23."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        driver_df = con.execute(
            """
            SELECT
                round_num,
                race_date,
                grand_prix,
                driver,
                driver_code,
                team,
                qualifying_position_raw,
                grid_position_num,
                is_pit_lane_start,
                race_classification_raw,
                race_time_gap_or_status,
                is_top10_finish
            FROM v_driver_weekend_clean
            ORDER BY round_num, grid_position_num
            """
        ).df()
        team_df = con.execute(
            "SELECT round_num, team, team_q1_gap_pct FROM v_team_weekend ORDER BY round_num, team"
        ).df()
    finally:
        con.close()

    featured = _build_chronological_features(driver_df, team_df)
    baseline_cols = ["grid_position_num"]
    form_cols = ["grid_position_num", "prior3_driver_top10_rate", "prior3_team_q1_gap_pct"]

    prediction_frames: list[pd.DataFrame] = []
    weekend_eval_rows: list[dict[str, Any]] = []

    for test_round in range(MODEL_INITIAL_TRAIN_ROUNDS + 1, TOTAL_ROUNDS + 1):
        train_df = featured[featured["round_num"] < test_round]
        test_df = featured[featured["round_num"] == test_round].copy()

        # Verify zero leakage: training rounds strictly precede test_round
        assert int(train_df["round_num"].max()) < test_round

        baseline_model = _make_logistic_pipeline()
        form_model = _make_logistic_pipeline()

        baseline_model.fit(train_df[baseline_cols], train_df["actual_top10"])
        form_model.fit(train_df[form_cols], train_df["actual_top10"])

        prob_grid = baseline_model.predict_proba(test_df[baseline_cols])[:, 1]
        prob_form = form_model.predict_proba(test_df[form_cols])[:, 1]

        test_df["train_rounds_max"] = test_round - 1
        test_df["prob_top10_grid_only"] = prob_grid
        test_df["prob_top10_grid_plus_form"] = prob_form
        test_df["brier_grid_only"] = (test_df["prob_top10_grid_only"] - test_df["actual_top10"]) ** 2
        test_df["brier_grid_plus_form"] = (test_df["prob_top10_grid_plus_form"] - test_df["actual_top10"]) ** 2
        test_df["brier_improvement_form_over_grid"] = (
            test_df["brier_grid_only"] - test_df["brier_grid_plus_form"]
        )

        brier_grid = float(brier_score_loss(test_df["actual_top10"], prob_grid))
        brier_form = float(brier_score_loss(test_df["actual_top10"], prob_form))

        # Standardized feature coefficients for interpretability on final split
        lr_form = form_model.named_steps["logreg"]
        weekend_eval_rows.append(
            {
                "round_num": test_round,
                "grand_prix": str(test_df["grand_prix"].iloc[0]),
                "train_rows": int(len(train_df)),
                "test_entrants": int(len(test_df)),
                "brier_grid_only": brier_grid,
                "brier_grid_plus_form": brier_form,
                "brier_diff_form_minus_grid": brier_form - brier_grid,
                "form_improved_weekend": bool(brier_form < brier_grid),
                "coef_grid_pos": float(lr_form.coef_[0][0]),
                "coef_prior3_top10": float(lr_form.coef_[0][1]),
                "coef_prior3_team_q1_gap": float(lr_form.coef_[0][2]),
            }
        )
        prediction_frames.append(test_df)

    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    eval_df = pd.DataFrame(weekend_eval_rows)

    mean_brier_grid = float(eval_df["brier_grid_only"].mean())
    mean_brier_form = float(eval_df["brier_grid_plus_form"].mean())
    overall_diff = mean_brier_form - mean_brier_grid

    predictions_df.to_csv(out_dir / "model_predictions.csv", index=False)
    eval_df.to_csv(out_dir / "model_weekend_evaluation.csv", index=False)

    summary = {
        "test_weekends": int(len(eval_df)),
        "test_predictions_count": int(len(predictions_df)),
        "mean_brier_grid_only": mean_brier_grid,
        "mean_brier_grid_plus_form": mean_brier_form,
        "overall_diff_form_minus_grid": overall_diff,
        "weekends_form_improved": int(eval_df["form_improved_weekend"].sum()),
        "best_form_weekend": eval_df.sort_values("brier_diff_form_minus_grid").iloc[0].to_dict(),
        "worst_form_weekend": eval_df.sort_values("brier_diff_form_minus_grid", ascending=False).iloc[0].to_dict(),
    }
    return {
        "summary": summary,
        "predictions": predictions_df,
        "weekend_eval": eval_df,
    }
