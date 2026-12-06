"""Season-wide rankings, Theil-Sen pace trends, LOO robustness checks, and highlights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from .config import (
    DUCKDB_PATH,
    MIN_CONSISTENCY_OBSERVATIONS,
    MIN_IMPROVEMENT_ROUNDS,
    PROCESSED_DATA_DIR,
    TOTAL_ROUNDS,
    VERIFIED_INCIDENT_CAUSES,
)


def compute_theil_sen_10(rounds: np.ndarray, values: np.ndarray, negate: bool = True) -> float:
    """Compute Theil-Sen median pairwise slope scaled per 10 rounds.

    When negate=True, positive values indicate gap/position closure (getting faster/better).
    """
    if len(rounds) < 2:
        return float("nan")
    order = np.argsort(rounds)
    res = theilslopes(values[order], rounds[order])
    slope = float(res.slope)
    return (-10.0 * slope) if negate else (10.0 * slope)


def _thirds_summary(frame: pd.DataFrame, value_col: str) -> dict[str, Any]:
    """Compute mean values for T1 (R1-8), T2 (R9-16), and T3 (R17-23) plus coverage flags."""
    t1 = frame.loc[frame["calendar_third"] == "T1", value_col].mean()
    t2 = frame.loc[frame["calendar_third"] == "T2", value_col].mean()
    t3 = frame.loc[frame["calendar_third"] == "T3", value_col].mean()
    thirds_count = int(frame.loc[frame[value_col].notna(), "calendar_third"].nunique())
    return {
        "thirds_covered": thirds_count,
        "t1_mean": float(t1) if pd.notna(t1) else np.nan,
        "t2_mean": float(t2) if pd.notna(t2) else np.nan,
        "t3_mean": float(t3) if pd.notna(t3) else np.nan,
        "t1_minus_t3": float(t1 - t3) if pd.notna(t1) and pd.notna(t3) else np.nan,
    }


def _team_q1_table(team_df: pd.DataFrame, use_both_cars_only: bool = False) -> pd.DataFrame:
    """Rank teams by Theil-Sen Q1 gap closure per 10 rounds."""
    col = "team_q1_gap_both_cars" if use_both_cars_only else "team_q1_gap_pct"
    rows: list[dict[str, Any]] = []
    for team, grp in team_df.groupby("team"):
        elig = grp.dropna(subset=[col]).sort_values("round_num")
        slope_q1 = compute_theil_sen_10(elig["round_num"].to_numpy(), elig[col].to_numpy(), negate=True)
        qpos_elig = grp.dropna(subset=["team_avg_qual_pos"]).sort_values("round_num")
        qual_pos_gain_10 = compute_theil_sen_10(
            qpos_elig["round_num"].to_numpy(), qpos_elig["team_avg_qual_pos"].to_numpy(), negate=True
        )
        pts_gain_10 = compute_theil_sen_10(
            grp["round_num"].to_numpy(), grp["team_gp_points"].to_numpy(), negate=False
        )
        rpos_elig = grp.dropna(subset=["team_median_race_pos"]).sort_values("round_num")
        race_pos_gain_10 = compute_theil_sen_10(
            rpos_elig["round_num"].to_numpy(), rpos_elig["team_median_race_pos"].to_numpy(), negate=True
        )
        thirds = _thirds_summary(elig, col)
        rows.append(
            {
                "team": team,
                "n_gps": int(len(elig)),
                "eligible_award": bool(len(elig) >= MIN_IMPROVEMENT_ROUNDS and thirds["thirds_covered"] == 3),
                "q1_closed_pp10": slope_q1,
                "t1_q1_gap": thirds["t1_mean"],
                "t2_q1_gap": thirds["t2_mean"],
                "t3_q1_gap": thirds["t3_mean"],
                "t1_minus_t3_q1": thirds["t1_minus_t3"],
                "qual_pos_gain_10": qual_pos_gain_10,
                "gp_pts_gain_10": pts_gain_10,
                "sunday_pos_gain_10": race_pos_gain_10,
                "gp_points_total": float(grp["team_gp_points"].sum()),
                "sprint_points_total": float(grp["team_sprint_points"].sum()),
                "total_points": float(grp["team_total_points"].sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values("q1_closed_pp10", ascending=False).reset_index(drop=True)
    out["rank_q1_improvement"] = out["q1_closed_pp10"].rank(ascending=False, method="min").astype(int)
    return out


def _driver_q1_table(driver_df: pd.DataFrame) -> pd.DataFrame:
    """Compute full-season Q1 trend for all 25 drivers, marking >=15 + 3-thirds eligibility."""
    rows: list[dict[str, Any]] = []
    for drv, grp in driver_df.groupby("driver"):
        grp = grp.sort_values("round_num")
        elig = grp.dropna(subset=["q1_gap_pct"])
        thirds = _thirds_summary(elig, "q1_gap_pct")
        eligible = bool(len(elig) >= MIN_IMPROVEMENT_ROUNDS and thirds["thirds_covered"] == 3)
        slope_q1 = compute_theil_sen_10(elig["round_num"].to_numpy(), elig["q1_gap_pct"].to_numpy(), negate=True)
        qpos_elig = grp.dropna(subset=["qualifying_position_num"])
        qual_pos_gain_10 = compute_theil_sen_10(
            qpos_elig["round_num"].to_numpy(), qpos_elig["qualifying_position_num"].to_numpy(), negate=True
        )
        teams_list = list(dict.fromkeys(grp["team"].tolist()))
        rows.append(
            {
                "driver": drv,
                "driver_code": grp["driver_code"].iloc[-1],
                "latest_team": grp["team"].iloc[-1],
                "teams_driven": " -> ".join(teams_list),
                "weekends_entered": int(len(grp)),
                "n_q1_valid": int(len(elig)),
                "thirds_covered": thirds["thirds_covered"],
                "eligible_award": eligible,
                "q1_closed_pp10": slope_q1,
                "t1_q1_gap": thirds["t1_mean"],
                "t2_q1_gap": thirds["t2_mean"],
                "t3_q1_gap": thirds["t3_mean"],
                "t1_minus_t3_q1": thirds["t1_minus_t3"],
                "qual_pos_gain_10": qual_pos_gain_10,
                "total_points": float(grp["total_weekend_points"].sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values(
        ["eligible_award", "q1_closed_pp10"], ascending=[False, False]
    ).reset_index(drop=True)
    elig_mask = out["eligible_award"]
    out["award_rank"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[elig_mask, "award_rank"] = (
        out.loc[elig_mask, "q1_closed_pp10"].rank(ascending=False, method="min").astype("Int64")
    )
    return out


def _teammate_pair_table(tm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute within-pair teammate Q1 trends separately per team and driver pairing."""
    # Canonical ordered pair per stint to avoid duplicate mirror rows in summary table
    canon = tm_df[tm_df["driver"] < tm_df["teammate"]].copy()
    rows: list[dict[str, Any]] = []
    for (team, da, db), grp in canon.groupby(["team", "driver", "teammate"]):
        grp = grp.sort_values("round_num")
        elig = grp.dropna(subset=["q1_gap_diff_vs_teammate"])
        thirds = _thirds_summary(elig, "q1_gap_diff_vs_teammate")
        eligible_headline = bool(len(elig) >= MIN_IMPROVEMENT_ROUNDS and thirds["thirds_covered"] == 3)
        # q1_gap_diff_vs_teammate = q1_gap_A - q1_gap_B; negative slope means A closed gap on B
        gain_a_on_b = compute_theil_sen_10(
            elig["round_num"].to_numpy(), elig["q1_gap_diff_vs_teammate"].to_numpy(), negate=True
        )
        # Express absolute turnaround regardless of alphabetical order
        faster_improving = da if (pd.notna(gain_a_on_b) and gain_a_on_b >= 0) else db
        abs_turnaround = abs(gain_a_on_b) if pd.notna(gain_a_on_b) else np.nan

        both_qpos = grp.dropna(subset=["driver_qual_pos", "teammate_qual_pos"])
        qpos_a_wins = int((both_qpos["driver_qual_pos"] < both_qpos["teammate_qual_pos"]).sum())
        qpos_b_wins = int((both_qpos["teammate_qual_pos"] < both_qpos["driver_qual_pos"]).sum())
        q1_a_wins = int((elig["q1_gap_diff_vs_teammate"] < 0).sum())
        q1_b_wins = int((elig["q1_gap_diff_vs_teammate"] > 0).sum())
        both_race = grp.dropna(subset=["driver_race_pos", "teammate_race_pos"])
        race_a_wins = int((both_race["driver_race_pos"] < both_race["teammate_race_pos"]).sum())
        race_b_wins = int((both_race["teammate_race_pos"] < both_race["driver_race_pos"]).sum())

        rows.append(
            {
                "team": team,
                "driver_a": da,
                "driver_b": db,
                "stint_rounds": int(len(grp)),
                "comparable_q1_rounds": int(len(elig)),
                "thirds_covered": thirds["thirds_covered"],
                "eligible_headline": eligible_headline,
                "driver_a_gain_on_b_pp10": gain_a_on_b,
                "gaining_driver": faster_improving,
                "abs_turnaround_pp10": abs_turnaround,
                "median_q1_diff_pct": float(elig["q1_gap_diff_vs_teammate"].median()) if len(elig) else np.nan,
                "t1_q1_diff": thirds["t1_mean"],
                "t2_q1_diff": thirds["t2_mean"],
                "t3_q1_diff": thirds["t3_mean"],
                "qual_pos_h2h": f"{da.split()[-1]} {qpos_a_wins}-{qpos_b_wins} {db.split()[-1]}",
                "q1_h2h": f"{da.split()[-1]} {q1_a_wins}-{q1_b_wins} {db.split()[-1]}",
                "race_cls_h2h": f"{da.split()[-1]} {race_a_wins}-{race_b_wins} {db.split()[-1]}",
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["eligible_headline", "abs_turnaround_pp10"], ascending=[False, False]
    ).reset_index(drop=True)


def _leave_one_gp_out(
    metric_name: str,
    full_df: pd.DataFrame,
    rank_fn: Callable[[pd.DataFrame], pd.DataFrame],
    entity_col: str,
    score_col: str,
    higher_is_better: bool = True,
    alt_comparison_note: str = "",
) -> dict[str, Any]:
    """Refit a full-season ranking 23 times omitting one GP at a time."""
    baseline = rank_fn(full_df).sort_values(score_col, ascending=not higher_is_better).reset_index(drop=True)
    leader = str(baseline.iloc[0][entity_col])
    leader_score = float(baseline.iloc[0][score_col])
    runner_up = str(baseline.iloc[1][entity_col])
    runner_up_score = float(baseline.iloc[1][score_col])
    margin = (leader_score - runner_up_score) if higher_is_better else (runner_up_score - leader_score)

    stays_first = 0
    flips: list[str] = []
    round_names = (
        full_df[["round_num", "grand_prix"]].drop_duplicates().set_index("round_num")["grand_prix"].to_dict()
    )

    for rnd in range(1, TOTAL_ROUNDS + 1):
        sub = full_df[full_df["round_num"] != rnd]
        ranked = rank_fn(sub).sort_values(score_col, ascending=not higher_is_better).reset_index(drop=True)
        loo_leader = str(ranked.iloc[0][entity_col])
        if loo_leader == leader:
            stays_first += 1
        else:
            flips.append(f"R{rnd} {round_names.get(rnd, '')} -> {loo_leader}")

    return {
        "metric": metric_name,
        "leader": leader,
        "leader_score": leader_score,
        "runner_up": runner_up,
        "runner_up_score": runner_up_score,
        "margin_to_second": float(margin),
        "stays_first_runs": stays_first,
        "total_runs": TOTAL_ROUNDS,
        "flip_rounds": "; ".join(flips) if flips else "None (23/23 stable)",
        "alternative_comparison": alt_comparison_note,
    }


def _build_loo_checks(
    driver_df: pd.DataFrame,
    team_df: pd.DataFrame,
    tm_df: pd.DataFrame,
) -> pd.DataFrame:
    """Run Leave-One-GP-Out stability checks across all season-wide rankings."""

    def rank_team_q1(sub_d: pd.DataFrame) -> pd.DataFrame:
        t = sub_d.groupby(["round_num", "calendar_third", "team"], as_index=False).agg(
            team_q1_gap_pct=("q1_gap_pct", "mean"),
            team_q1_gap_both_cars=("q1_gap_pct", lambda s: s.mean() if s.notna().sum() == 2 else np.nan),
            team_avg_qual_pos=("qualifying_position_num", "mean"),
            team_gp_points=("race_points_num", "sum"),
            team_sprint_points=("sprint_points_num", "sum"),
            team_total_points=("total_weekend_points", "sum"),
            team_median_race_pos=("race_classification_num", "median"),
        )
        return _team_q1_table(t, use_both_cars_only=False)

    def rank_team_q1_both_cars(sub_d: pd.DataFrame) -> pd.DataFrame:
        t = sub_d.groupby(["round_num", "calendar_third", "team"], as_index=False).agg(
            team_q1_gap_pct=("q1_gap_pct", "mean"),
            team_q1_gap_both_cars=("q1_gap_pct", lambda s: s.mean() if s.notna().sum() == 2 else np.nan),
            team_avg_qual_pos=("qualifying_position_num", "mean"),
            team_gp_points=("race_points_num", "sum"),
            team_sprint_points=("sprint_points_num", "sum"),
            team_total_points=("total_weekend_points", "sum"),
            team_median_race_pos=("race_classification_num", "median"),
        )
        return _team_q1_table(t, use_both_cars_only=True)

    def rank_driver_q1(sub_d: pd.DataFrame) -> pd.DataFrame:
        tbl = _driver_q1_table(sub_d)
        return tbl[tbl["eligible_award"]].copy()

    def rank_race_iqr(sub_d: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for drv, g in sub_d.groupby("driver"):
            vals = g["race_classification_num"].dropna()
            if len(vals) >= MIN_CONSISTENCY_OBSERVATIONS:
                iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                rows.append({"driver": drv, "race_pos_iqr": iqr, "race_pos_median": float(np.median(vals))})
        return pd.DataFrame(rows).sort_values(["race_pos_iqr", "race_pos_median"])

    def rank_q1_iqr(sub_d: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for drv, g in sub_d.groupby("driver"):
            vals = g["q1_gap_pct"].dropna()
            if len(vals) >= MIN_CONSISTENCY_OBSERVATIONS:
                iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                rows.append({"driver": drv, "q1_gap_iqr": iqr})
        return pd.DataFrame(rows).sort_values("q1_gap_iqr")

    def rank_team_sunday_pts(sub_d: pd.DataFrame) -> pd.DataFrame:
        t = sub_d.groupby(["round_num", "team"], as_index=False)["race_points_num"].sum()
        rows = [
            {
                "team": tm,
                "gp_pts_gain_10": compute_theil_sen_10(g["round_num"].to_numpy(), g["race_points_num"].to_numpy(), negate=False),
            }
            for tm, g in t.groupby("team")
        ]
        return pd.DataFrame(rows).sort_values("gp_pts_gain_10", ascending=False)

    def rank_team_sunday_pos(sub_d: pd.DataFrame) -> pd.DataFrame:
        t = sub_d.groupby(["round_num", "team"], as_index=False)["race_classification_num"].median().dropna()
        rows = [
            {
                "team": tm,
                "sunday_pos_gain_10": compute_theil_sen_10(g["round_num"].to_numpy(), g["race_classification_num"].to_numpy(), negate=True),
            }
            for tm, g in t.groupby("team")
        ]
        return pd.DataFrame(rows).sort_values("sunday_pos_gain_10", ascending=False)

    def rank_ground_gained(sub_d: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for drv, g in sub_d.groupby("driver"):
            vals = g["places_gained"].dropna()
            if len(vals) >= MIN_CONSISTENCY_OBSERVATIONS:
                rows.append({"driver": drv, "median_gain": float(np.median(vals)), "mean_gain": float(np.mean(vals))})
        return pd.DataFrame(rows).sort_values(["median_gain", "mean_gain"], ascending=[False, False])

    def rank_teammate_turnaround(sub_d: pd.DataFrame) -> pd.DataFrame:
        pairs = sub_d.merge(sub_d, on=["round_num", "calendar_third", "team"], suffixes=("_a", "_b"))
        pairs = pairs[pairs["driver_a"] < pairs["driver_b"]].copy()
        pairs["q1_diff"] = pairs["q1_gap_pct_a"] - pairs["q1_gap_pct_b"]
        rows = []
        for (team, da, db), g in pairs.groupby(["team", "driver_a", "driver_b"]):
            elig = g.dropna(subset=["q1_diff"]).sort_values("round_num")
            if len(elig) >= MIN_IMPROVEMENT_ROUNDS and elig["calendar_third"].nunique() == 3:
                sl = abs(compute_theil_sen_10(elig["round_num"].to_numpy(), elig["q1_diff"].to_numpy(), negate=True))
                rows.append({"pair": f"{team}: {da} vs {db}", "abs_turnaround_pp10": sl})
        return pd.DataFrame(rows).sort_values("abs_turnaround_pp10", ascending=False)

    checks = [
        _leave_one_gp_out(
            "Team Q1 Pace Improvement (pp/10 rounds)",
            driver_df,
            rank_team_q1,
            "team",
            "q1_closed_pp10",
            True,
            "Aston Martin also leads T1->T3 Q1 drop (-1.00 pp), though qualifying position (+0.83 pos/10 Racing Bulls vs +0.71 Aston Martin/Red Bull) and GP points (+9.55 pts/10 Red Bull vs 0.00 Aston Martin) reverse the top rank because Aston Martin started >3.3% back.",
        ),
        _leave_one_gp_out(
            "Team Q1 Pace Improvement (strictly both-car Q1 rounds)",
            driver_df,
            rank_team_q1_both_cars,
            "team",
            "q1_closed_pp10",
            True,
            "Requiring both cars to post a valid Q1 time yields identical #1 (Aston Martin) and #2 (Red Bull Racing) with 23/23 stability.",
        ),
        _leave_one_gp_out(
            "Driver Q1 Pace Improvement (pp/10 rounds, >=15 & 3 thirds)",
            driver_df,
            rank_driver_q1,
            "driver",
            "q1_closed_pp10",
            True,
            "Alonso (+0.59) and Stroll (+0.49) improve together in Aston Martin (team-wide gain); Isack Hadjar (#3, +0.21) leads drivers who also closed on a competitive teammate.",
        ),
        _leave_one_gp_out(
            "Driver Race Classification Consistency (IQR, >=12 cls)",
            driver_df,
            rank_race_iqr,
            "driver",
            "race_pos_iqr",
            False,
            "Hulkenberg (IQR 1.50, median P11) beats champion Kimi Antonelli (IQR 2.00, median P2). T1/T3 consistency highlights midfield clustering vs front-runner dominance.",
        ),
        _leave_one_gp_out(
            "Driver Q1 Pace Consistency (IQR pp, >=12 Q1s)",
            driver_df,
            rank_q1_iqr,
            "driver",
            "q1_gap_iqr",
            False,
            "Very tight 0.044 pp margin between Ferrari teammates Hamilton (0.336) and Leclerc (0.380); flips to Leclerc when Australia R1 or Austria R8 is omitted.",
        ),
        _leave_one_gp_out(
            "Team Sunday GP Points Improvement (pts/10 rounds)",
            driver_df,
            rank_team_sunday_pts,
            "team",
            "gp_pts_gain_10",
            True,
            "Reverses Q1-improvement leader Aston Martin: Red Bull (+9.55 pts/10) and McLaren (+6.00 pts/10) turned late-season Sundays into podiums while Aston Martin gained 0.00 pts/10.",
        ),
        _leave_one_gp_out(
            "Team Sunday Median Finish Improvement (pos/10 rounds)",
            driver_df,
            rank_team_sunday_pos,
            "team",
            "sunday_pos_gain_10",
            True,
            "Red Bull (+0.625 pos/10) holds 20/23 LOO runs; omitting China (R2), Las Vegas (R21), or Abu Dhabi (R23) tips the median-position slope to Aston Martin (+0.387 pos/10).",
        ),
        _leave_one_gp_out(
            "Driver Ground Gained (Median grid - finish, >=12 starts)",
            driver_df,
            rank_ground_gained,
            "driver",
            "median_gain",
            True,
            "Back-of-grid starters Perez (P20->P16, +4.0 med) and Alonso (P18->P16, +3.0 med) have more room to climb; Verstappen (+2.0 med) leads top-10 starters and converts 3/3 outside-top-10 starts.",
        ),
        _leave_one_gp_out(
            "Headline Teammate Q1 Turnaround (|pp/10 rounds|, >=15 & 3 thirds)",
            driver_df,
            rank_teammate_turnaround,
            "pair",
            "abs_turnaround_pp10",
            True,
            "Mercedes (Russell gaining +0.266 pp/10 on Antonelli in Q1) stays #1 in Q1 swing, though Antonelli still leads final qualifying H2H (13-10) and race H2H (15-6).",
        ),
    ]
    return pd.DataFrame(checks)


def run_analytics(
    db_path: Path = DUCKDB_PATH,
    out_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Execute SQL queries, compute Theil-Sen/LOO rankings and highlights, and export CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        driver_df = con.execute("SELECT * FROM v_driver_weekend_clean ORDER BY round_num, grid_position_num").df()
        team_df = con.execute("SELECT * FROM v_team_weekend ORDER BY round_num, team").df()
        tm_df = con.execute("SELECT * FROM v_driver_vs_teammate").df()
        driver_standings = con.execute("SELECT * FROM v_driver_standings").df()
        constructor_standings = con.execute("SELECT * FROM v_constructor_standings").df()
        team_cum = con.execute("SELECT * FROM v_team_cumulative_by_round").df()
        rb_mclaren = con.execute("SELECT * FROM v_rb_vs_mclaren_fight").df()
        driver_consistency = con.execute("SELECT * FROM v_driver_consistency").df()
        driver_ground = con.execute("SELECT * FROM v_driver_ground_gained").df()
        ground_bands = con.execute("SELECT * FROM v_ground_gained_by_band").df()
        missed_t10 = con.execute("SELECT * FROM v_missed_top10_opportunities").df()
        missed_summary = con.execute("SELECT * FROM v_driver_top10_opportunity_summary").df()
        driver_5gp = con.execute("SELECT * FROM v_driver_rolling_5gp").df()
        team_5gp = con.execute("SELECT * FROM v_team_rolling_5gp").df()
    finally:
        con.close()

    team_q1 = _team_q1_table(team_df, use_both_cars_only=False)
    team_q1_both = _team_q1_table(team_df, use_both_cars_only=True)[["team", "n_gps", "q1_closed_pp10"]].rename(
        columns={"n_gps": "n_gps_both_cars", "q1_closed_pp10": "q1_closed_pp10_both_cars"}
    )
    team_q1 = team_q1.merge(team_q1_both, on="team", how="left")

    driver_q1 = _driver_q1_table(driver_df)
    teammate_trends = _teammate_pair_table(tm_df)
    loo_checks = _build_loo_checks(driver_df, team_df, tm_df)

    # Best 5-GP stretch per driver & per team (from overlapping calendar windows)
    best_driver_5gp = (
        driver_5gp.sort_values(["window_5gp_points", "end_round"], ascending=[False, True])
        .groupby("driver", as_index=False)
        .first()
        .assign(entity_type="Driver")
        .rename(columns={"driver": "entity"})
    )
    best_team_5gp = (
        team_5gp.sort_values(["window_5gp_points", "end_round"], ascending=[False, True])
        .groupby("team", as_index=False)
        .first()
        .assign(entity_type="Constructor")
        .rename(columns={"team": "entity"})
    )
    best_5gp_stretches = pd.concat([best_team_5gp, best_driver_5gp], ignore_index=True)

    # Enrich missed top-10 opportunities with verified causes
    missed_t10["documented_cause"] = missed_t10.apply(
        lambda r: VERIFIED_INCIDENT_CAUSES.get(
            (int(r["round_num"]), str(r["driver"])),
            "Finished outside points in race"
            if r["missed_outcome_type"] == "Classified outside points"
            else f"{r['missed_outcome_type']} (Lap {r['race_laps_int']})",
        ),
        axis=1,
    )

    exports = {
        "driver_standings": driver_standings,
        "constructor_standings": constructor_standings,
        "team_cumulative_by_round": team_cum,
        "team_q1_improvement": team_q1,
        "driver_q1_improvement": driver_q1,
        "teammate_q1_trends": teammate_trends,
        "driver_consistency": driver_consistency,
        "team_sunday_trends": team_df,
        "driver_ground_gained": driver_ground,
        "ground_gained_by_band": ground_bands,
        "leave_one_gp_out_checks": loo_checks,
        "constructors_fight_rb_mclaren": rb_mclaren,
        "best_5gp_stretches": best_5gp_stretches,
        "missed_top10_opportunities": missed_t10,
        "driver_top10_opportunity_summary": missed_summary,
        "teammate_turnaround_series": tm_df,
    }
    for name, frame in exports.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)

    exports["driver_weekend_clean"] = driver_df
    return exports
