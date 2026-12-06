-- 03_streaks_and_teammates.sql
-- Best 5-consecutive-GP scoring runs (GP points only) and within-pair teammate comparisons.

CREATE OR REPLACE VIEW v_calendar_rounds AS
SELECT DISTINCT
    round_num,
    race_date,
    grand_prix,
    calendar_third,
    is_sprint_weekend
FROM v_driver_weekend_clean
ORDER BY round_num;

CREATE OR REPLACE VIEW v_driver_rolling_5gp AS
WITH all_drivers AS (
    SELECT
        driver,
        COUNT(*) AS rounds_entered,
        AVG(race_points_num) AS season_gp_avg
    FROM v_driver_weekend_clean
    GROUP BY driver
),
spine AS (
    SELECT
        d.driver,
        d.rounds_entered,
        d.season_gp_avg,
        c.round_num,
        c.grand_prix,
        COALESCE(w.race_points_num, 0.0) AS gp_points,
        CASE WHEN w.driver IS NOT NULL THEN 1 ELSE 0 END AS entered_flag
    FROM all_drivers d
    CROSS JOIN v_calendar_rounds c
    LEFT JOIN v_driver_weekend_clean w
        ON d.driver = w.driver AND c.round_num = w.round_num
),
windows AS (
    SELECT
        driver,
        rounds_entered,
        season_gp_avg,
        round_num AS end_round,
        grand_prix AS end_grand_prix,
        FIRST_VALUE(round_num) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS start_round,
        FIRST_VALUE(grand_prix) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS start_grand_prix,
        COUNT(*) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS calendar_window_len,
        SUM(entered_flag) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS starts_in_window,
        SUM(gp_points) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS window_5gp_points,
        AVG(gp_points) OVER (
            PARTITION BY driver ORDER BY round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS window_5gp_avg
    FROM spine
)
SELECT
    *,
    window_5gp_avg - season_gp_avg AS lift_vs_season_avg
FROM windows
WHERE calendar_window_len = 5;

CREATE OR REPLACE VIEW v_team_rolling_5gp AS
WITH team_season AS (
    SELECT team, AVG(team_gp_points) AS season_gp_avg
    FROM v_team_weekend
    GROUP BY team
),
windows AS (
    SELECT
        w.team,
        s.season_gp_avg,
        w.round_num AS end_round,
        w.grand_prix AS end_grand_prix,
        FIRST_VALUE(w.round_num) OVER (
            PARTITION BY w.team ORDER BY w.round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS start_round,
        FIRST_VALUE(w.grand_prix) OVER (
            PARTITION BY w.team ORDER BY w.round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS start_grand_prix,
        COUNT(*) OVER (
            PARTITION BY w.team ORDER BY w.round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS calendar_window_len,
        SUM(w.team_gp_points) OVER (
            PARTITION BY w.team ORDER BY w.round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS window_5gp_points,
        AVG(w.team_gp_points) OVER (
            PARTITION BY w.team ORDER BY w.round_num ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS window_5gp_avg
    FROM v_team_weekend w
    JOIN team_season s ON w.team = s.team
)
SELECT
    *,
    window_5gp_avg - season_gp_avg AS lift_vs_season_avg
FROM windows
WHERE calendar_window_len = 5;

CREATE OR REPLACE VIEW v_driver_vs_teammate AS
WITH joined AS (
    SELECT
        a.round_num,
        a.race_date,
        a.grand_prix,
        a.calendar_third,
        a.team,
        a.driver,
        b.driver AS teammate,
        a.q1_gap_pct AS driver_q1_gap_pct,
        b.q1_gap_pct AS teammate_q1_gap_pct,
        a.q1_gap_pct - b.q1_gap_pct AS q1_gap_diff_vs_teammate,
        a.qualifying_position_num AS driver_qual_pos,
        b.qualifying_position_num AS teammate_qual_pos,
        a.race_classification_num AS driver_race_pos,
        b.race_classification_num AS teammate_race_pos,
        a.race_points_num AS driver_gp_points,
        b.race_points_num AS teammate_gp_points
    FROM v_driver_weekend_clean a
    JOIN v_driver_weekend_clean b
        ON a.round_num = b.round_num
       AND a.team = b.team
       AND a.driver <> b.driver
)
SELECT
    *,
    COUNT(*) OVER (PARTITION BY team, driver, teammate) AS stint_rounds,
    COUNT(q1_gap_diff_vs_teammate) OVER (PARTITION BY team, driver, teammate) AS comparable_q1_rounds
FROM joined
ORDER BY team, driver, teammate, round_num;
