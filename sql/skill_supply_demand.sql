-- Week 2 Task 1: Skill Supply & Job Demand (SQLite)
-- Uses pre-aggregated CTEs with COUNT(DISTINCT ...) before dual LEFT JOINs onto
-- skills to prevent M x N intermediate row explosion while preserving skills
-- with zero verified candidates or zero active jobs.

WITH verified_supply AS (
    SELECT
        cs.skill_id,
        COUNT(DISTINCT cs.candidate_id) AS verified_candidates
    FROM candidate_skills AS cs
    WHERE cs.verified = 1
    GROUP BY cs.skill_id
),
active_demand AS (
    SELECT
        js.skill_id,
        COUNT(DISTINCT js.job_id) AS active_jobs
    FROM job_skills AS js
    WHERE js.is_active = 1
    GROUP BY js.skill_id
)
SELECT
    s.name AS skill_name,
    COALESCE(vs.verified_candidates, 0) AS verified_candidates,
    COALESCE(ad.active_jobs, 0) AS active_jobs
FROM skills AS s
LEFT JOIN verified_supply AS vs
    ON vs.skill_id = s.id
LEFT JOIN active_demand AS ad
    ON ad.skill_id = s.id
ORDER BY
    active_jobs DESC,
    skill_name ASC;
