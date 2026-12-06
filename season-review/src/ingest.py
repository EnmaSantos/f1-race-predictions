"""Ingest and validate the 2026 F1 season CSV into DuckDB and execute SQL views."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .config import (
    DUCKDB_PATH,
    EXPECTED_DRIVERS,
    EXPECTED_ROWS,
    EXPECTED_SPRINT_ROUNDS,
    EXPECTED_SPRINT_ROWS,
    EXPECTED_TEAMS,
    GRID_NOTES_PATH,
    MANIFEST_PATH,
    OFFICIAL_DRIVER_TOTALS,
    OFFICIAL_TEAM_TOTALS,
    PROCESSED_DATA_DIR,
    RAW_CSV_PATH,
    SQL_DIR,
    TOTAL_ROUNDS,
)
from .refresh import EXPECTED_COLUMNS


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_pit_lane_dataframe(notes_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load grid notes and flattened pit-lane starter rows from grid_notes_2026.json."""
    if not notes_path.exists():
        return (
            pd.DataFrame(columns=["round_num", "grand_prix", "grid_source", "note"]),
            pd.DataFrame(columns=["round_num", "driver"]),
        )
    payload = json.loads(notes_path.read_text(encoding="utf-8"))
    note_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    for item in payload.get("rounds", []):
        rnd = int(item["round"])
        note_rows.append(
            {
                "round_num": rnd,
                "grand_prix": item["grand_prix"],
                "grid_source": item["grid_source"],
                "note": item.get("note", ""),
            }
        )
        for drv in item.get("pit_lane_start_drivers", []):
            pit_rows.append({"round_num": rnd, "driver": drv})
    notes_df = pd.DataFrame(note_rows)
    pits_df = pd.DataFrame(pit_rows) if pit_rows else pd.DataFrame(columns=["round_num", "driver"])
    return notes_df, pits_df


def run_ingestion(
    csv_path: Path = RAW_CSV_PATH,
    notes_path: Path = GRID_NOTES_PATH,
    db_path: Path = DUCKDB_PATH,
    sql_dir: Path = SQL_DIR,
    manifest_path: Path = MANIFEST_PATH,
    validation_out_path: Path = PROCESSED_DATA_DIR / "validation_report.json",
) -> dict[str, Any]:
    """Load CSV + grid notes into DuckDB, execute SQL views, and validate totals."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")

    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")

    notes_df, pits_df = _load_pit_lane_dataframe(notes_path)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    validation_out_path.parent.mkdir(parents=True, exist_ok=True)

    csv_sha = sha256_file(csv_path)
    notes_sha = sha256_file(notes_path) if notes_path.exists() else None
    ingested_at = datetime.now(timezone.utc).isoformat()

    meta_df = pd.DataFrame(
        [
            {
                "ingested_at_utc": ingested_at,
                "csv_path": str(csv_path),
                "csv_sha256": csv_sha,
                "notes_sha256": notes_sha or "",
                "row_count": len(raw_df),
            }
        ]
    )

    con = duckdb.connect(str(db_path))
    try:
        con.register("_raw_df", raw_df)
        con.register("_notes_df", notes_df)
        con.register("_pits_df", pits_df)
        con.register("_meta_df", meta_df)

        con.execute("CREATE OR REPLACE TABLE raw_driver_weekend AS SELECT * FROM _raw_df")
        con.execute("CREATE OR REPLACE TABLE grid_notes AS SELECT * FROM _notes_df")
        con.execute("CREATE OR REPLACE TABLE pit_lane_starts AS SELECT * FROM _pits_df")
        con.execute("CREATE OR REPLACE TABLE ingestion_metadata AS SELECT * FROM _meta_df")

        sql_files = sorted(sql_dir.glob("*.sql"))
        for sql_file in sql_files:
            con.execute(sql_file.read_text(encoding="utf-8"))

        validation = validate_database(con)
    finally:
        con.close()

    manifest = {
        "season": 2026,
        "generated_at_utc": ingested_at,
        "inputs": {
            "raw_csv": {"path": str(csv_path.name), "sha256": csv_sha, "rows": len(raw_df)},
            "grid_notes": {
                "path": str(notes_path.name),
                "sha256": notes_sha,
                "pit_lane_starts": int(len(pits_df)),
            },
        },
        "sql_files": [p.name for p in sorted(sql_dir.glob("*.sql"))],
        "validation_passed": validation["all_checks_passed"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    validation_out_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def validate_database(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Run strict integrity, key uniqueness, and official-standings checks in DuckDB."""
    summary_row = con.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT round_num) AS distinct_rounds,
            COUNT(DISTINCT driver) AS distinct_drivers,
            COUNT(DISTINCT team) AS distinct_teams,
            COUNT(DISTINCT (round_num, driver_number_int)) AS pk_round_number,
            COUNT(DISTINCT (round_num, driver_code)) AS pk_round_code,
            COUNT(DISTINCT (round_num, driver)) AS pk_round_driver,
            SUM(CASE WHEN is_sprint_weekend THEN 1 ELSE 0 END) AS sprint_rows,
            COUNT(DISTINCT CASE WHEN is_sprint_weekend THEN round_num END) AS sprint_rounds,
            SUM(CASE WHEN NOT has_qualifying_row THEN 1 ELSE 0 END) AS missing_qual_rows,
            SUM(CASE WHEN is_classified AND is_retirement THEN 1 ELSE 0 END) AS classified_with_dnf,
            SUM(CASE WHEN is_dns THEN 1 ELSE 0 END) AS dns_rows,
            SUM(CASE WHEN is_pit_lane_start THEN 1 ELSE 0 END) AS pit_lane_starts
        FROM v_driver_weekend_clean
        """
    ).fetchone()

    keys = [
        "total_rows",
        "distinct_rounds",
        "distinct_drivers",
        "distinct_teams",
        "pk_round_number",
        "pk_round_code",
        "pk_round_driver",
        "sprint_rows",
        "sprint_rounds",
        "missing_qual_rows",
        "classified_with_dnf",
        "dns_rows",
        "pit_lane_starts",
    ]
    counts = dict(zip(keys, [int(v) for v in summary_row]))

    team_rows = con.execute("SELECT team, CAST(total_points AS INTEGER) FROM v_constructor_standings").fetchall()
    team_totals = {team: pts for team, pts in team_rows}
    team_diffs = {
        t: {"expected": OFFICIAL_TEAM_TOTALS.get(t), "actual": team_totals.get(t)}
        for t in set(OFFICIAL_TEAM_TOTALS) | set(team_totals)
        if OFFICIAL_TEAM_TOTALS.get(t) != team_totals.get(t)
    }

    driver_rows = con.execute("SELECT driver, CAST(total_points AS INTEGER) FROM v_driver_standings").fetchall()
    driver_totals = {drv: pts for drv, pts in driver_rows}
    driver_diffs = {
        d: {"expected": OFFICIAL_DRIVER_TOTALS.get(d), "actual": driver_totals.get(d)}
        for d in set(OFFICIAL_DRIVER_TOTALS) | set(driver_totals)
        if OFFICIAL_DRIVER_TOTALS.get(d) != driver_totals.get(d)
    }

    seat_changes = con.execute(
        """
        SELECT driver, COUNT(DISTINCT team) AS team_count, STRING_AGG(DISTINCT team, ' / ') AS teams
        FROM v_driver_weekend_clean
        GROUP BY driver
        HAVING COUNT(DISTINCT team) > 1
        ORDER BY driver
        """
    ).fetchall()

    checks = {
        "row_count_matches_506": counts["total_rows"] == EXPECTED_ROWS,
        "rounds_match_23": counts["distinct_rounds"] == TOTAL_ROUNDS,
        "drivers_match_25": counts["distinct_drivers"] == EXPECTED_DRIVERS,
        "teams_match_11": counts["distinct_teams"] == EXPECTED_TEAMS,
        "primary_keys_unique": (
            counts["pk_round_number"] == EXPECTED_ROWS
            and counts["pk_round_code"] == EXPECTED_ROWS
            and counts["pk_round_driver"] == EXPECTED_ROWS
        ),
        "sprint_rows_match_132_across_6_rounds": (
            counts["sprint_rows"] == EXPECTED_SPRINT_ROWS
            and counts["sprint_rounds"] == EXPECTED_SPRINT_ROUNDS
        ),
        "missing_qualifying_rows_match_5": counts["missing_qual_rows"] == 5,
        "official_team_points_exact": len(team_diffs) == 0,
        "official_driver_points_exact": len(driver_diffs) == 0,
    }
    all_passed = all(checks.values())
    if not all_passed:
        raise AssertionError(f"Validation checks failed: {checks}; team_diffs={team_diffs}; driver_diffs={driver_diffs}")

    return {
        "all_checks_passed": all_passed,
        "checks": checks,
        "counts": counts,
        "team_points_diffs": team_diffs,
        "driver_points_diffs": driver_diffs,
        "seat_changes": [
            {"driver": d, "team_count": int(cnt), "teams": t} for d, cnt, t in seat_changes
        ],
    }
