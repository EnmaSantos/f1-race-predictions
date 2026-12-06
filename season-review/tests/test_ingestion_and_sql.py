"""Tests for CSV ingestion, DuckDB SQL views, lap parsing, and official standings totals."""

from __future__ import annotations

import duckdb

from src.config import DUCKDB_PATH, OFFICIAL_DRIVER_TOTALS, OFFICIAL_TEAM_TOTALS
from src.ingest import run_ingestion


def test_ingestion_and_official_totals() -> None:
    validation = run_ingestion()
    assert validation["all_checks_passed"] is True
    assert validation["counts"]["total_rows"] == 506
    assert validation["counts"]["distinct_rounds"] == 23
    assert validation["counts"]["distinct_drivers"] == 25
    assert validation["counts"]["distinct_teams"] == 11
    assert validation["counts"]["sprint_rows"] == 132
    assert validation["counts"]["sprint_rounds"] == 6
    assert validation["counts"]["missing_qual_rows"] == 5
    assert validation["counts"]["classified_with_dnf"] == 10
    assert validation["counts"]["dns_rows"] == 9
    assert validation["counts"]["pit_lane_starts"] == 14
    assert validation["team_points_diffs"] == {}
    assert validation["driver_points_diffs"] == {}


def test_sql_views_and_edge_cases() -> None:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        # 1. Numeric classification coexisting with DNF must have is_classified=True and took_flag=False
        dnf_classified = con.execute(
            """
            SELECT round_num, driver, race_classification_num, race_time_gap_or_status, is_classified, is_retirement, took_flag
            FROM v_driver_weekend_clean
            WHERE is_classified AND is_retirement
            """
        ).df()
        assert len(dnf_classified) == 10
        assert bool((~dnf_classified["took_flag"]).all())

        # 2. Blank Sprint points on regular weekends stay NULL; Sprint weekends preserve 0
        non_sprint_nulls = con.execute(
            "SELECT COUNT(*) FROM v_driver_weekend_clean WHERE NOT is_sprint_weekend AND sprint_points_num IS NOT NULL"
        ).fetchone()[0]
        sprint_zeros = con.execute(
            "SELECT COUNT(*) FROM v_driver_weekend_clean WHERE is_sprint_weekend AND sprint_points_num = 0"
        ).fetchone()[0]
        assert non_sprint_nulls == 0
        assert sprint_zeros > 0

        # 3. Seat changes keep driver-team history separated per weekend
        lawson_teams = con.execute(
            "SELECT team, COUNT(*) FROM v_driver_weekend_clean WHERE driver = 'Liam Lawson' GROUP BY team ORDER BY team"
        ).fetchall()
        assert dict(lawson_teams) == {"Racing Bulls": 20, "Red Bull Racing": 3}

        # 4. Constructor standings match official points exactly
        c_rows = con.execute("SELECT team, CAST(total_points AS INTEGER) FROM v_constructor_standings").fetchall()
        assert dict(c_rows) == OFFICIAL_TEAM_TOTALS

        # 5. Driver standings match official points exactly
        d_rows = con.execute("SELECT driver, CAST(total_points AS INTEGER) FROM v_driver_standings").fetchall()
        assert dict(d_rows) == OFFICIAL_DRIVER_TOTALS

        # 6. Red Bull vs McLaren fight finishes 485-484 (+1) after entering Abu Dhabi tied at 456-456
        r22, r23 = con.execute(
            "SELECT rb_cum_total_pts, mclaren_cum_total_pts, rb_cum_lead FROM v_rb_vs_mclaren_fight WHERE round_num IN (22, 23) ORDER BY round_num"
        ).fetchall()
        assert (int(r22[0]), int(r22[1]), int(r22[2])) == (456, 456, 0)
        assert (int(r23[0]), int(r23[1]), int(r23[2])) == (485, 484, 1)
    finally:
        con.close()
