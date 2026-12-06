-- 04_rankings_and_opportunities.sql
-- Consistency rankings (with ties), race-day ground gained by starting band,
-- and top-10 starts that ended outside the points.

CREATE OR REPLACE VIEW v_driver_consistency AS
WITH agg AS (
    SELECT
        w.driver,
        ds.teams_driven,
        COUNT(*) AS weekends_entered,
        SUM(CASE WHEN w.is_started THEN 1 ELSE 0 END) AS starts,
        SUM(CASE WHEN w.is_classified THEN 1 ELSE 0 END) AS n_classified,
        SUM(CASE WHEN w.took_flag THEN 1 ELSE 0 END) AS n_took_flag,
        SUM(CASE WHEN w.is_retirement THEN 1 ELSE 0 END) AS n_retirements,
        SUM(CASE WHEN w.is_dns THEN 1 ELSE 0 END) AS n_dns,
        MEDIAN(w.race_classification_num) AS race_pos_median,
        QUANTILE_CONT(w.race_classification_num, 0.75) - QUANTILE_CONT(w.race_classification_num, 0.25) AS race_pos_iqr,
        COUNT(w.q1_gap_pct) AS n_q1_valid,
        MEDIAN(w.q1_gap_pct) AS q1_gap_median,
        QUANTILE_CONT(w.q1_gap_pct, 0.75) - QUANTILE_CONT(w.q1_gap_pct, 0.25) AS q1_gap_iqr
    FROM v_driver_weekend_clean w
    JOIN v_driver_standings ds ON w.driver = ds.driver
    GROUP BY w.driver, ds.teams_driven
)
SELECT
    *,
    (n_classified >= 12) AS eligible_race_consistency,
    (n_q1_valid >= 12) AS eligible_q1_consistency,
    CASE
        WHEN n_classified >= 12 THEN
            RANK() OVER (
                PARTITION BY (n_classified >= 12)
                ORDER BY ROUND(race_pos_iqr, 6) ASC
            )
        ELSE NULL
    END AS race_iqr_rank_with_ties,
    CASE
        WHEN n_q1_valid >= 12 THEN
            RANK() OVER (
                PARTITION BY (n_q1_valid >= 12)
                ORDER BY ROUND(q1_gap_iqr, 6) ASC
            )
        ELSE NULL
    END AS q1_iqr_rank_with_ties
FROM agg
ORDER BY eligible_race_consistency DESC, race_pos_iqr ASC NULLS LAST, race_pos_median ASC NULLS LAST;

CREATE OR REPLACE VIEW v_driver_ground_gained AS
WITH agg AS (
    SELECT
        w.driver,
        ds.teams_driven,
        COUNT(*) AS weekends_entered,
        COUNT(w.places_gained) AS eligible_starts,
        SUM(CASE WHEN w.is_dns THEN 1 ELSE 0 END) AS nonstarts,
        SUM(CASE WHEN w.is_started AND NOT w.is_classified THEN 1 ELSE 0 END) AS unclassified_starts,
        SUM(CASE WHEN w.is_pit_lane_start THEN 1 ELSE 0 END) AS pit_lane_starts,
        MEDIAN(w.grid_position_num) FILTER (WHERE w.places_gained IS NOT NULL) AS median_grid_pos,
        MEDIAN(w.race_classification_num) FILTER (WHERE w.places_gained IS NOT NULL) AS median_finish_pos,
        MEDIAN(w.places_gained) AS median_places_gained,
        AVG(w.places_gained) AS mean_places_gained,
        SUM(CASE WHEN w.is_started AND w.grid_position_num > 10 THEN 1 ELSE 0 END) AS starts_outside_top10,
        SUM(CASE WHEN w.is_started AND w.grid_position_num > 10 AND w.is_top10_finish THEN 1 ELSE 0 END) AS outside_top10_to_top10
    FROM v_driver_weekend_clean w
    JOIN v_driver_standings ds ON w.driver = ds.driver
    GROUP BY w.driver, ds.teams_driven
)
SELECT
    *,
    CASE
        WHEN starts_outside_top10 > 0 THEN 1.0 * outside_top10_to_top10 / starts_outside_top10
        ELSE NULL
    END AS outside_top10_conversion_rate,
    (eligible_starts >= 12) AS eligible_gain_ranking,
    CASE
        WHEN eligible_starts >= 12 THEN
            RANK() OVER (
                PARTITION BY (eligible_starts >= 12)
                ORDER BY ROUND(median_places_gained, 6) DESC
            )
        ELSE NULL
    END AS gain_rank_with_ties
FROM agg
ORDER BY eligible_gain_ranking DESC, median_places_gained DESC NULLS LAST, mean_places_gained DESC NULLS LAST;

CREATE OR REPLACE VIEW v_ground_gained_by_band AS
SELECT
    driver,
    starting_band,
    COUNT(*) AS total_entries,
    COUNT(places_gained) AS eligible_starts,
    SUM(CASE WHEN is_dns THEN 1 ELSE 0 END) AS nonstarts,
    SUM(CASE WHEN is_started AND NOT is_classified THEN 1 ELSE 0 END) AS unclassified_starts,
    SUM(CASE WHEN is_pit_lane_start THEN 1 ELSE 0 END) AS pit_lane_starts,
    MEDIAN(places_gained) AS median_places_gained,
    AVG(places_gained) AS mean_places_gained
FROM v_driver_weekend_clean
GROUP BY driver, starting_band
ORDER BY driver, starting_band;

CREATE OR REPLACE VIEW v_missed_top10_opportunities AS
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
    race_classification_num,
    race_laps_int,
    race_time_gap_or_status,
    race_points_num,
    CASE
        WHEN is_dns THEN 'Non-start (DNS)'
        WHEN is_retirement THEN 'Retirement (DNF)'
        WHEN is_classified AND race_points_num = 0 THEN 'Classified outside points'
        ELSE 'Other unclassified'
    END AS missed_outcome_type
FROM v_driver_weekend_clean
WHERE grid_position_num <= 10
  AND race_points_num = 0
ORDER BY round_num, grid_position_num;

CREATE OR REPLACE VIEW v_driver_top10_opportunity_summary AS
SELECT
    w.driver,
    ds.teams_driven,
    COUNT(*) AS top10_grid_opportunities,
    SUM(CASE WHEN w.race_points_num > 0 THEN 1 ELSE 0 END) AS converted_to_points,
    SUM(CASE WHEN w.race_points_num = 0 THEN 1 ELSE 0 END) AS missed_points_count,
    SUM(CASE WHEN w.race_points_num = 0 AND w.is_classified AND NOT w.is_retirement THEN 1 ELSE 0 END) AS classified_no_points,
    SUM(CASE WHEN w.race_points_num = 0 AND w.is_retirement THEN 1 ELSE 0 END) AS retirements_from_top10,
    SUM(CASE WHEN w.race_points_num = 0 AND w.is_dns THEN 1 ELSE 0 END) AS nonstarts_from_top10,
    SUM(CASE WHEN w.race_points_num = 0 AND w.is_qualifying_dq THEN 1 ELSE 0 END) AS qual_dq_count
FROM v_driver_weekend_clean w
JOIN v_driver_standings ds ON w.driver = ds.driver
WHERE w.grid_position_num <= 10
GROUP BY w.driver, ds.teams_driven
ORDER BY missed_points_count DESC, top10_grid_opportunities DESC, w.driver;
