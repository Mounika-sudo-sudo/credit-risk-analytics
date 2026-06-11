-- Credit risk portfolio analysis in SQL (SQLite dialect)
-- Run via: python src/run_sql.py
-- Demonstrates: aggregation, CASE, window functions, CTEs, ranking

-- 1. Default rate and exposure by grade
SELECT grade,
       COUNT(*)                                   AS n_loans,
       ROUND(SUM(loan_amount), 0)                 AS exposure,
       ROUND(AVG(defaulted) * 100, 2)             AS default_rate_pct,
       ROUND(SUM(loss_amount), 0)                 AS realized_losses
FROM loans
GROUP BY grade
ORDER BY grade;

-- 2. Vintage curve: default rate by origination year with portfolio comparison
WITH portfolio AS (SELECT AVG(defaulted) AS avg_pd FROM loans)
SELECT origination_year,
       COUNT(*)                                          AS n_loans,
       ROUND(AVG(defaulted) * 100, 2)                    AS default_rate_pct,
       ROUND((AVG(defaulted) - p.avg_pd) * 100, 2)       AS vs_portfolio_pp
FROM loans, portfolio p
GROUP BY origination_year
ORDER BY origination_year;

-- 3. Top-3 riskiest purposes within each grade (window function)
WITH purpose_risk AS (
    SELECT grade, purpose,
           AVG(defaulted) * 100 AS default_rate_pct,
           COUNT(*)             AS n_loans,
           ROW_NUMBER() OVER (PARTITION BY grade
                              ORDER BY AVG(defaulted) DESC) AS risk_rank
    FROM loans
    GROUP BY grade, purpose
    HAVING COUNT(*) >= 50
)
SELECT grade, purpose, ROUND(default_rate_pct, 2) AS default_rate_pct, n_loans
FROM purpose_risk
WHERE risk_rank <= 3
ORDER BY grade, risk_rank;

-- 4. Risk-tier migration table: score band x DTI band default matrix
SELECT CASE WHEN credit_score < 620 THEN '1. <620'
            WHEN credit_score < 660 THEN '2. 620-659'
            WHEN credit_score < 700 THEN '3. 660-699'
            WHEN credit_score < 740 THEN '4. 700-739'
            ELSE '5. 740+' END                     AS score_band,
       ROUND(AVG(CASE WHEN dti < 25 THEN defaulted END) * 100, 2) AS low_dti_pd,
       ROUND(AVG(CASE WHEN dti >= 25 THEN defaulted END) * 100, 2) AS high_dti_pd
FROM loans
GROUP BY score_band
ORDER BY score_band;

-- 5. State concentration with cumulative share (running total window)
WITH state_exp AS (
    SELECT state, SUM(loan_amount) AS exposure
    FROM loans GROUP BY state
)
SELECT state, ROUND(exposure, 0) AS exposure,
       ROUND(100.0 * exposure / SUM(exposure) OVER (), 1)              AS share_pct,
       ROUND(100.0 * SUM(exposure) OVER (ORDER BY exposure DESC)
             / SUM(exposure) OVER (), 1)                                AS cumulative_share_pct
FROM state_exp
ORDER BY exposure DESC;
