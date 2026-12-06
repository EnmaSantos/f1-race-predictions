-- 01_schema_and_clean_views.sql
-- Cleans raw 2026 F1 driver-weekend records, parses lap times safely,
-- preserves raw classifications/status strings, and derives explicit flags.

CREATE OR REPLACE MACRO parse_lap_seconds(raw_val) AS (
    CASE
        WHEN raw_val IS NULL OR TRIM(raw_val) = '' THEN NULL
        WHEN UPPER(TRIM(raw_val)) IN ('DNF', 'DNS', 'DQ', 'RT', 'NC', 'DNQ') THEN NULL
        WHEN CONTAINS(TRIM(raw_val), ':') THEN
            TRY_CAST(SPLIT_PART(TRIM(raw_val), ':', 1) AS DOUBLE) * 60.0
            + TRY_CAST(SPLIT_PART(TRIM(raw_val), ':', 2) AS DOUBLE)
        ELSE TRY_CAST(TRIM(raw_val) AS DOUBLE)
    END
);

CREATE OR REPLACE VIEW v_driver_weekend_clean AS
WITH base AS (
    SELECT
        TRY_CAST(r.season AS INTEGER) AS season,
        TRY_CAST(r.round AS INTEGER) AS round_num,
        TRY_CAST(r.race_date AS DATE) AS race_date,
        r.grand_prix,
        CASE
            WHEN TRY_CAST(r.round AS INTEGER) BETWEEN 1 AND 8 THEN 'T1'
            WHEN TRY_CAST(r.round AS INTEGER) BETWEEN 9 AND 16 THEN 'T2'
            ELSE 'T3'
        END AS calendar_third,
        TRY_CAST(r.driver_number AS INTEGER) AS driver_number_int,
        r.driver_number,
        r.driver_code,
        r.driver,
        r.team,
        r.qualifying_position AS qualifying_position_raw,
        TRY_CAST(r.qualifying_position AS INTEGER) AS qualifying_position_num,
        (TRIM(COALESCE(r.qualifying_position, '')) <> '' OR TRIM(COALESCE(r.q1, '')) <> '') AS has_qualifying_row,
        (UPPER(TRIM(COALESCE(r.qualifying_position, ''))) = 'DQ') AS is_qualifying_dq,
        r.q1 AS q1_raw,
        r.q2 AS q2_raw,
        r.q3 AS q3_raw,
        parse_lap_seconds(r.q1) AS q1_seconds,
        parse_lap_seconds(r.q2) AS q2_seconds,
        parse_lap_seconds(r.q3) AS q3_seconds,
        TRY_CAST(r.grid_position AS INTEGER) AS grid_position_num,
        CASE
            WHEN TRY_CAST(r.grid_position AS INTEGER) BETWEEN 1 AND 5 THEN 'P1-P5'
            WHEN TRY_CAST(r.grid_position AS INTEGER) BETWEEN 6 AND 10 THEN 'P6-P10'
            WHEN TRY_CAST(r.grid_position AS INTEGER) BETWEEN 11 AND 15 THEN 'P11-P15'
            ELSE 'P16-P22'
        END AS starting_band,
        (p.driver IS NOT NULL) AS is_pit_lane_start,
        r.race_classification AS race_classification_raw,
        TRY_CAST(r.race_classification AS INTEGER) AS race_classification_num,
        TRY_CAST(r.race_laps AS INTEGER) AS race_laps_int,
        r.race_time_gap_or_status,
        COALESCE(TRY_CAST(r.race_points AS DOUBLE), 0.0) AS race_points_num,
        r.sprint_classification AS sprint_classification_raw,
        TRY_CAST(r.sprint_classification AS INTEGER) AS sprint_classification_num,
        NULLIF(TRIM(r.sprint_points), '') AS sprint_points_raw,
        TRY_CAST(NULLIF(TRIM(r.sprint_points), '') AS DOUBLE) AS sprint_points_num,
        (TRIM(COALESCE(r.sprint_source, '')) <> '') AS is_sprint_weekend,
        COALESCE(TRY_CAST(r.race_points AS DOUBLE), 0.0)
            + COALESCE(TRY_CAST(NULLIF(TRIM(r.sprint_points), '') AS DOUBLE), 0.0) AS total_weekend_points,
        (UPPER(TRIM(COALESCE(r.race_time_gap_or_status, ''))) = 'DNS') AS is_dns,
        (UPPER(TRIM(COALESCE(r.race_time_gap_or_status, ''))) <> 'DNS') AS is_started,
        (TRY_CAST(r.race_classification AS INTEGER) IS NOT NULL) AS is_classified,
        (UPPER(TRIM(COALESCE(r.race_time_gap_or_status, ''))) = 'DNF') AS is_retirement,
        (
            TRY_CAST(r.race_classification AS INTEGER) IS NOT NULL
            AND UPPER(TRIM(COALESCE(r.race_time_gap_or_status, ''))) NOT IN ('DNF', 'DNS')
        ) AS took_flag,
        (
            TRY_CAST(r.race_classification AS INTEGER) IS NOT NULL
            AND TRY_CAST(r.race_classification AS INTEGER) <= 10
        ) AS is_top10_finish,
        r.race_source,
        r.qualifying_source,
        r.grid_source,
        r.sprint_source
    FROM raw_driver_weekend r
    LEFT JOIN pit_lane_starts p
        ON TRY_CAST(r.round AS INTEGER) = p.round_num
       AND r.driver = p.driver
)
SELECT
    *,
    MIN(q1_seconds) OVER (PARTITION BY round_num) AS fastest_q1_seconds,
    CASE
        WHEN q1_seconds IS NOT NULL AND MIN(q1_seconds) OVER (PARTITION BY round_num) > 0 THEN
            100.0 * (q1_seconds / MIN(q1_seconds) OVER (PARTITION BY round_num) - 1.0)
        ELSE NULL
    END AS q1_gap_pct,
    CASE
        WHEN is_started AND is_classified AND grid_position_num IS NOT NULL THEN
            grid_position_num - race_classification_num
        ELSE NULL
    END AS places_gained
FROM base;

CREATE OR REPLACE VIEW v_team_weekend AS
WITH agg AS (
    SELECT
        season,
        round_num,
        race_date,
        grand_prix,
        calendar_third,
        team,
        BOOL_OR(is_sprint_weekend) AS is_sprint_weekend,
        COUNT(q1_gap_pct) AS valid_q1_cars,
        AVG(q1_gap_pct) AS team_q1_gap_pct,
        CASE WHEN COUNT(q1_gap_pct) = 2 THEN AVG(q1_gap_pct) ELSE NULL END AS team_q1_gap_both_cars,
        AVG(qualifying_position_num) AS team_avg_qual_pos,
        AVG(grid_position_num) AS team_avg_grid_pos,
        SUM(race_points_num) AS team_gp_points,
        SUM(COALESCE(sprint_points_num, 0.0)) AS team_sprint_points,
        SUM(total_weekend_points) AS team_total_points,
        MEDIAN(race_classification_num) AS team_median_race_pos,
        SUM(CASE WHEN is_classified THEN 1 ELSE 0 END) AS team_classified_cars,
        SUM(CASE WHEN is_retirement THEN 1 ELSE 0 END) AS team_retirements,
        SUM(CASE WHEN is_dns THEN 1 ELSE 0 END) AS team_dns_count
    FROM v_driver_weekend_clean
    GROUP BY season, round_num, race_date, grand_prix, calendar_third, team
)
SELECT
    *,
    AVG(team_gp_points) OVER (
        PARTITION BY team
        ORDER BY round_num
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS trailing5_gp_points_mean,
    AVG(team_median_race_pos) OVER (
        PARTITION BY team
        ORDER BY round_num
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS trailing5_median_pos_mean
FROM agg;
