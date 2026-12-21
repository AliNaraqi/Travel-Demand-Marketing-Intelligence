CREATE OR REPLACE VIEW mart_market_segments AS
SELECT
    hotel_type,
    DATE_TRUNC('month', arrival_date) AS arrival_month,
    market_segment,
    distribution_channel,
    COUNT(*) AS bookings,
    SUM(is_canceled) AS cancellations,
    100.0 * SUM(is_canceled) / NULLIF(COUNT(*), 0) AS cancellation_rate_pct,
    SUM(CASE WHEN is_canceled = 0 AND adr_issue = 'ok' THEN adr * stay_nights ELSE 0 END) AS estimated_booking_value
FROM fact_bookings
WHERE eligible
GROUP BY 1, 2, 3, 4;
