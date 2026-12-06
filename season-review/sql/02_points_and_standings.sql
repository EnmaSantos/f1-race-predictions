-- 02_points_and_standings.sql
-- Season standings (separating GP vs Sprint points), cumulative points progression,
-- and the Red Bull Racing vs McLaren constructors' fight.

CREATE OR REPLACE VIEW v_driver_standings AS
WITH driver_teams AS (
    SELECT
        driver,
        STRING_AGG(team, ' -> ' ORDER BY first_round) AS teams_driven
    FROM (
        SELECT driver, team, MIN(round_num) AS first_round
        FROM v_driver_weekend_clean
        GROUP BY driver, team
    )
    GROUP BY driver
)
SELECT
    w.driver,
    w.driver_code,
    dt.teams_driven,
    COUNT(*) AS weekends_entered,
    SUM(CASE WHEN w.is_started THEN 1 ELSE 0 END) AS starts,
    SUM(CASE WHEN w.is_classified THEN 1 ELSE 0 END) AS classified_finishes,
    SUM(CASE WHEN w.took_flag THEN 1 ELSE 0 END) AS flagged_finishes,
    SUM(CASE WHEN w.is_retirement THEN 1 ELSE 0 END) AS retirements,
    SUM(CASE WHEN w.is_dns THEN 1 ELSE 0 END) AS nonstarts,
    SUM(CASE WHEN w.race_classification_num = 1 THEN 1 ELSE 0 END) AS gp_wins,
    SUM(CASE WHEN w.race_classification_num <= 3 THEN 1 ELSE 0 END) AS gp_podiums,
    SUM(CASE WHEN w.is_top10_finish THEN 1 ELSE 0 END) AS gp_top10s,
    SUM(CASE WHEN w.qualifying_position_num = 1 THEN 1 ELSE 0 END) AS poles,
    SUM(CASE WHEN w.sprint_classification_num = 1 THEN 1 ELSE 0 END) AS sprint_wins,
    SUM(w.race_points_num) AS gp_points,
    SUM(COALESCE(w.sprint_points_num, 0.0)) AS sprint_points,
    SUM(w.total_weekend_points) AS total_points,
    RANK() OVER (ORDER BY SUM(w.total_weekend_points) DESC, SUM(CASE WHEN w.race_classification_num = 1 THEN 1 ELSE 0 END) DESC) AS championship_rank
FROM v_driver_weekend_clean w
JOIN driver_teams dt ON w.driver = dt.driver
GROUP BY w.driver, w.driver_code, dt.teams_driven
ORDER BY championship_rank, w.driver;

CREATE OR REPLACE VIEW v_constructor_standings AS
SELECT
    team,
    COUNT(DISTINCT round_num) AS weekends,
    SUM(CASE WHEN is_started THEN 1 ELSE 0 END) AS car_starts,
    SUM(CASE WHEN is_classified THEN 1 ELSE 0 END) AS classified_finishes,
    SUM(CASE WHEN is_retirement THEN 1 ELSE 0 END) AS retirements,
    SUM(CASE WHEN is_dns THEN 1 ELSE 0 END) AS nonstarts,
    SUM(CASE WHEN race_classification_num = 1 THEN 1 ELSE 0 END) AS gp_wins,
    SUM(CASE WHEN race_classification_num <= 3 THEN 1 ELSE 0 END) AS gp_podiums,
    SUM(CASE WHEN qualifying_position_num = 1 THEN 1 ELSE 0 END) AS poles,
    SUM(CASE WHEN sprint_classification_num = 1 THEN 1 ELSE 0 END) AS sprint_wins,
    SUM(race_points_num) AS gp_points,
    SUM(COALESCE(sprint_points_num, 0.0)) AS sprint_points,
    SUM(total_weekend_points) AS total_points,
    RANK() OVER (ORDER BY SUM(total_weekend_points) DESC, SUM(CASE WHEN race_classification_num = 1 THEN 1 ELSE 0 END) DESC) AS constructor_rank
FROM v_driver_weekend_clean
GROUP BY team
ORDER BY constructor_rank, team;

CREATE OR REPLACE VIEW v_team_cumulative_by_round AS
SELECT
    round_num,
    race_date,
    grand_prix,
    team,
    is_sprint_weekend,
    team_gp_points,
    team_sprint_points,
    team_total_points,
    SUM(team_gp_points) OVER (PARTITION BY team ORDER BY round_num) AS cum_gp_points,
    SUM(team_sprint_points) OVER (PARTITION BY team ORDER BY round_num) AS cum_sprint_points,
    SUM(team_total_points) OVER (PARTITION BY team ORDER BY round_num) AS cum_total_points
FROM v_team_weekend
ORDER BY round_num, cum_total_points DESC;

CREATE OR REPLACE VIEW v_rb_vs_mclaren_fight AS
WITH paired AS (
    SELECT
        round_num,
        race_date,
        grand_prix,
        BOOL_OR(is_sprint_weekend) AS is_sprint_weekend,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN team_gp_points END) AS rb_gp_pts,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN team_sprint_points END) AS rb_sprint_pts,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN team_total_points END) AS rb_total_pts,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN cum_gp_points END) AS rb_cum_gp_pts,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN cum_sprint_points END) AS rb_cum_sprint_pts,
        MAX(CASE WHEN team = 'Red Bull Racing' THEN cum_total_points END) AS rb_cum_total_pts,
        MAX(CASE WHEN team = 'McLaren' THEN team_gp_points END) AS mclaren_gp_pts,
        MAX(CASE WHEN team = 'McLaren' THEN team_sprint_points END) AS mclaren_sprint_pts,
        MAX(CASE WHEN team = 'McLaren' THEN team_total_points END) AS mclaren_total_pts,
        MAX(CASE WHEN team = 'McLaren' THEN cum_gp_points END) AS mclaren_cum_gp_pts,
        MAX(CASE WHEN team = 'McLaren' THEN cum_sprint_points END) AS mclaren_cum_sprint_pts,
        MAX(CASE WHEN team = 'McLaren' THEN cum_total_points END) AS mclaren_cum_total_pts
    FROM v_team_cumulative_by_round
    WHERE team IN ('Red Bull Racing', 'McLaren')
    GROUP BY round_num, race_date, grand_prix
),
with_lags AS (
    SELECT
        *,
        rb_gp_pts - mclaren_gp_pts AS gp_swing_rb_minus_mcl,
        rb_sprint_pts - mclaren_sprint_pts AS sprint_swing_rb_minus_mcl,
        rb_total_pts - mclaren_total_pts AS total_swing_rb_minus_mcl,
        rb_cum_total_pts - mclaren_cum_total_pts AS rb_cum_lead,
        LAG(rb_cum_total_pts - mclaren_cum_total_pts) OVER (ORDER BY round_num) AS prev_rb_cum_lead
    FROM paired
)
SELECT
    *,
    CASE
        WHEN rb_cum_lead > 0 THEN 'Red Bull Racing'
        WHEN rb_cum_lead < 0 THEN 'McLaren'
        ELSE 'Tied'
    END AS leader_after_round,
    CASE
        WHEN prev_rb_cum_lead IS NULL THEN FALSE
        WHEN (rb_cum_lead > 0 AND prev_rb_cum_lead <= 0)
          OR (rb_cum_lead < 0 AND prev_rb_cum_lead >= 0)
          OR (rb_cum_lead = 0 AND prev_rb_cum_lead <> 0) THEN TRUE
        ELSE FALSE
    END AS status_or_lead_changed
FROM with_lags
ORDER BY round_num;
