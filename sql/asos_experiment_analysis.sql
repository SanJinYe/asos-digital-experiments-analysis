-- ASOS Digital Experiments: EDA and fixed-horizon A/B testing
-- Run with psql from the project root:
--   psql -d YOUR_DATABASE -f sql/asos_experiment_analysis.sql

DROP VIEW IF EXISTS v_asos_fixed_horizon_results;
DROP VIEW IF EXISTS v_asos_final_checkpoints;
DROP VIEW IF EXISTS v_asos_checkpoint_quality;
DROP VIEW IF EXISTS v_asos_experiment_structure;
DROP VIEW IF EXISTS v_asos_metric_profile;
DROP TABLE IF EXISTS asos_experiment_checkpoints;

CREATE TABLE asos_experiment_checkpoints (
    experiment_id text NOT NULL,
    variant_id integer NOT NULL,
    metric_id integer NOT NULL,
    time_since_start double precision NOT NULL,
    count_c double precision NOT NULL,
    count_t double precision NOT NULL,
    mean_c double precision NOT NULL,
    mean_t double precision NOT NULL,
    variance_c double precision,
    variance_t double precision
);

\copy asos_experiment_checkpoints FROM 'data/asos_dataset.csv' WITH (FORMAT csv, HEADER true)

CREATE INDEX idx_asos_checkpoint_key
    ON asos_experiment_checkpoints (experiment_id, variant_id, metric_id, time_since_start);

CREATE OR REPLACE VIEW v_asos_experiment_structure AS
WITH experiment_variants AS (
    SELECT
        experiment_id,
        COUNT(DISTINCT variant_id) AS variant_count,
        COUNT(DISTINCT metric_id) AS metric_count,
        COUNT(DISTINCT (variant_id, metric_id)) AS series_count,
        MIN(time_since_start) AS min_time_since_start,
        MAX(time_since_start) AS max_time_since_start,
        COUNT(*) AS checkpoint_rows
    FROM asos_experiment_checkpoints
    GROUP BY experiment_id
)
SELECT
    *,
    variant_count > 1 AS is_multi_arm
FROM experiment_variants;

CREATE OR REPLACE VIEW v_asos_metric_profile AS
SELECT
    metric_id,
    COUNT(*) AS checkpoint_rows,
    COUNT(DISTINCT experiment_id) AS experiment_count,
    COUNT(DISTINCT (experiment_id, variant_id)) AS experiment_variant_count,
    MIN(mean_c) AS min_mean_c,
    MAX(mean_c) AS max_mean_c,
    MIN(mean_t) AS min_mean_t,
    MAX(mean_t) AS max_mean_t,
    SUM(CASE WHEN variance_c IS NULL THEN 1 ELSE 0 END) AS missing_variance_c_rows,
    SUM(CASE WHEN variance_t IS NULL THEN 1 ELSE 0 END) AS missing_variance_t_rows
FROM asos_experiment_checkpoints
GROUP BY metric_id;

CREATE OR REPLACE VIEW v_asos_checkpoint_quality AS
WITH ordered AS (
    SELECT
        *,
        LAG(time_since_start) OVER key_window AS prev_time_since_start,
        LAG(count_c) OVER key_window AS prev_count_c,
        LAG(count_t) OVER key_window AS prev_count_t,
        COUNT(*) OVER (
            PARTITION BY experiment_id, variant_id, metric_id, time_since_start
        ) AS duplicate_time_rows
    FROM asos_experiment_checkpoints
    WINDOW key_window AS (
        PARTITION BY experiment_id, variant_id, metric_id
        ORDER BY time_since_start
    )
),
row_flags AS (
    SELECT
        experiment_id,
        variant_id,
        metric_id,
        COUNT(*) AS checkpoint_count,
        MIN(time_since_start) AS min_time_since_start,
        MAX(time_since_start) AS max_time_since_start,
        SUM(CASE WHEN duplicate_time_rows > 1 THEN 1 ELSE 0 END) AS duplicate_checkpoint_rows,
        SUM(CASE WHEN prev_time_since_start IS NOT NULL
                  AND time_since_start <= prev_time_since_start THEN 1 ELSE 0 END) AS non_increasing_time_rows,
        SUM(CASE WHEN prev_count_c IS NOT NULL AND count_c < prev_count_c THEN 1 ELSE 0 END) AS count_c_decrease_rows,
        SUM(CASE WHEN prev_count_t IS NOT NULL AND count_t < prev_count_t THEN 1 ELSE 0 END) AS count_t_decrease_rows
    FROM ordered
    GROUP BY experiment_id, variant_id, metric_id
)
SELECT
    *,
    duplicate_checkpoint_rows > 0 AS has_duplicate_checkpoint,
    non_increasing_time_rows > 0 AS has_non_increasing_time,
    count_c_decrease_rows > 0 AS has_count_c_decrease,
    count_t_decrease_rows > 0 AS has_count_t_decrease
FROM row_flags;

CREATE OR REPLACE VIEW v_asos_final_checkpoints AS
SELECT
    experiment_id,
    variant_id,
    metric_id,
    time_since_start,
    count_c,
    count_t,
    mean_c,
    mean_t,
    variance_c,
    variance_t
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY experiment_id, variant_id, metric_id
            ORDER BY time_since_start DESC
        ) AS rn
    FROM asos_experiment_checkpoints
) ranked
WHERE rn = 1;

CREATE OR REPLACE VIEW v_asos_fixed_horizon_results AS
WITH base AS (
    SELECT
        f.*,
        s.is_multi_arm,
        (mean_t - mean_c) AS absolute_effect,
        CASE WHEN mean_c <> 0 THEN (mean_t - mean_c) / mean_c END AS relative_lift,
        (
            variance_c IS NOT NULL
            AND variance_t IS NOT NULL
            AND count_c > 1
            AND count_t > 1
            AND variance_c >= 0
            AND variance_t >= 0
        ) AS is_testable
    FROM v_asos_final_checkpoints f
    JOIN v_asos_experiment_structure s
        USING (experiment_id)
),
stats AS (
    SELECT
        *,
        CASE
            WHEN is_testable
                THEN sqrt(variance_c / count_c + variance_t / count_t)
        END AS standard_error,
        CASE
            WHEN is_testable
                THEN sqrt(
                    ((count_c - 1) * variance_c + (count_t - 1) * variance_t)
                    / NULLIF(count_c + count_t - 2, 0)
                )
        END AS pooled_sd
    FROM base
),
welch AS (
    SELECT
        *,
        CASE
            WHEN is_testable AND standard_error > 0
                THEN absolute_effect / standard_error
        END AS t_stat,
        CASE
            WHEN is_testable
                 AND (variance_c / count_c + variance_t / count_t) > 0
                 AND (
                    power(variance_c / count_c, 2) / NULLIF(count_c - 1, 0)
                    + power(variance_t / count_t, 2) / NULLIF(count_t - 1, 0)
                 ) > 0
                THEN power(variance_c / count_c + variance_t / count_t, 2)
                    / (
                        power(variance_c / count_c, 2) / NULLIF(count_c - 1, 0)
                        + power(variance_t / count_t, 2) / NULLIF(count_t - 1, 0)
                    )
        END AS welch_df,
        CASE
            WHEN is_testable AND pooled_sd > 0
                THEN absolute_effect / pooled_sd
        END AS cohens_d,
        CASE
            WHEN is_testable AND pooled_sd > 0
                THEN absolute_effect / pooled_sd
        END AS standardized_effect
    FROM stats
),
normal_approx AS (
    SELECT
        *,
        -- PostgreSQL has no portable Student-t CDF. The SQL view exposes a
        -- normal approximation; the Notebook computes exact Welch p-values.
        CASE
            WHEN t_stat IS NULL THEN NULL
            ELSE
                CASE
                    WHEN abs(t_stat) > 8 THEN 0.0
                    ELSE 2 * (
                        1 - (
                            1 - 0.3989422804014327 * exp(-0.5 * abs(t_stat) * abs(t_stat))
                                * (
                                    0.319381530 * (1 / (1 + 0.2316419 * abs(t_stat)))
                                    - 0.356563782 * power((1 / (1 + 0.2316419 * abs(t_stat))), 2)
                                    + 1.781477937 * power((1 / (1 + 0.2316419 * abs(t_stat))), 3)
                                    - 1.821255978 * power((1 / (1 + 0.2316419 * abs(t_stat))), 4)
                                    + 1.330274429 * power((1 / (1 + 0.2316419 * abs(t_stat))), 5)
                                )
                        )
                    )
                END
        END AS p_value_normal_approx
    FROM welch
)
SELECT
    experiment_id,
    variant_id,
    metric_id,
    is_multi_arm,
    time_since_start,
    count_c,
    count_t,
    mean_c,
    mean_t,
    variance_c,
    variance_t,
    is_testable,
    absolute_effect,
    relative_lift,
    standard_error,
    t_stat,
    welch_df,
    absolute_effect - 1.959963984540054 * standard_error AS ci95_low_normal_approx,
    absolute_effect + 1.959963984540054 * standard_error AS ci95_high_normal_approx,
    cohens_d,
    standardized_effect,
    p_value_normal_approx
FROM normal_approx;
