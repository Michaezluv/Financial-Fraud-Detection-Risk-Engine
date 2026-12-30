-- Point-in-time behavioral features.
-- Every window is strictly historical: the current transaction and any future
-- row are excluded from velocity, baseline, and recency calculations.
-- Each velocity horizon is aggregated independently so that joining the
-- three windows cannot fan out counts or amounts.

CREATE OR REPLACE TABLE pit_features AS
WITH ordered AS (
    SELECT
        tx_id,
        user_id,
        CAST(event_ts AS TIMESTAMPTZ) AS event_ts,
        CAST(amount AS DOUBLE) AS amount,
        merchant_category,
        channel,
        country,
        device_id,
        CAST(is_fraud AS INTEGER) AS is_fraud,
        source
    FROM transactions
),
vel_1h AS (
    SELECT
        t.tx_id,
        COUNT(h.tx_id) AS vel_1h_count,
        COALESCE(SUM(h.amount), 0.0) AS vel_1h_amount
    FROM ordered t
    LEFT JOIN ordered h
        ON h.user_id = t.user_id
       AND (h.event_ts < t.event_ts OR (h.event_ts = t.event_ts AND h.tx_id < t.tx_id))
       AND h.event_ts >= t.event_ts - INTERVAL 1 HOUR
    GROUP BY t.tx_id
),
vel_6h AS (
    SELECT
        t.tx_id,
        COUNT(h.tx_id) AS vel_6h_count,
        COALESCE(SUM(h.amount), 0.0) AS vel_6h_amount
    FROM ordered t
    LEFT JOIN ordered h
        ON h.user_id = t.user_id
       AND (h.event_ts < t.event_ts OR (h.event_ts = t.event_ts AND h.tx_id < t.tx_id))
       AND h.event_ts >= t.event_ts - INTERVAL 6 HOUR
    GROUP BY t.tx_id
),
vel_24h AS (
    SELECT
        t.tx_id,
        COUNT(h.tx_id) AS vel_24h_count,
        COALESCE(SUM(h.amount), 0.0) AS vel_24h_amount
    FROM ordered t
    LEFT JOIN ordered h
        ON h.user_id = t.user_id
       AND (h.event_ts < t.event_ts OR (h.event_ts = t.event_ts AND h.tx_id < t.tx_id))
       AND h.event_ts >= t.event_ts - INTERVAL 24 HOUR
    GROUP BY t.tx_id
),
baselines AS (
    SELECT
        tx_id,
        user_id,
        event_ts,
        amount,
        merchant_category,
        channel,
        country,
        device_id,
        is_fraud,
        source,
        AVG(amount) OVER w_hist AS user_hist_mean,
        STDDEV_SAMP(amount) OVER w_hist AS user_hist_std,
        COUNT(*) OVER w_hist AS user_hist_count,
        LAG(event_ts) OVER w_order AS prev_event_ts
    FROM ordered
    WINDOW
        w_order AS (PARTITION BY user_id ORDER BY event_ts, tx_id),
        w_hist AS (
            PARTITION BY user_id
            ORDER BY event_ts, tx_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
)
SELECT
    b.tx_id,
    b.user_id,
    b.event_ts,
    b.amount,
    LN(1.0 + b.amount) AS log_amount,
    b.merchant_category,
    b.channel,
    b.country,
    b.device_id,
    b.is_fraud,
    b.source,
    EXTRACT(HOUR FROM b.event_ts) AS hour_of_day,
    EXTRACT(DOW FROM b.event_ts) AS day_of_week,
    SIN(2 * PI() * EXTRACT(HOUR FROM b.event_ts) / 24.0) AS hour_sin,
    COS(2 * PI() * EXTRACT(HOUR FROM b.event_ts) / 24.0) AS hour_cos,
    SIN(2 * PI() * EXTRACT(DOW FROM b.event_ts) / 7.0) AS dow_sin,
    COS(2 * PI() * EXTRACT(DOW FROM b.event_ts) / 7.0) AS dow_cos,
    CASE WHEN EXTRACT(DOW FROM b.event_ts) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
    CASE WHEN EXTRACT(HOUR FROM b.event_ts) < 6 OR EXTRACT(HOUR FROM b.event_ts) >= 22 THEN 1 ELSE 0 END AS is_night,
    v1.vel_1h_count,
    v1.vel_1h_amount,
    v6.vel_6h_count,
    v6.vel_6h_amount,
    v24.vel_24h_count,
    v24.vel_24h_amount,
    COALESCE(b.user_hist_mean, b.amount) AS user_hist_mean,
    COALESCE(b.user_hist_std, 0.0) AS user_hist_std,
    COALESCE(b.user_hist_count, 0) AS user_hist_count,
    CASE
        WHEN b.user_hist_count IS NULL OR b.user_hist_count < 2 OR COALESCE(b.user_hist_std, 0) = 0 THEN 0.0
        ELSE (b.amount - b.user_hist_mean) / b.user_hist_std
    END AS amount_zscore,
    CASE
        WHEN b.prev_event_ts IS NULL THEN 604800.0
        ELSE GREATEST(DATE_DIFF('second', b.prev_event_ts, b.event_ts), 0)
    END AS seconds_since_last_tx,
    CASE WHEN b.prev_event_ts IS NULL THEN 1 ELSE 0 END AS is_first_tx
FROM baselines b
JOIN vel_1h v1 USING (tx_id)
JOIN vel_6h v6 USING (tx_id)
JOIN vel_24h v24 USING (tx_id);
