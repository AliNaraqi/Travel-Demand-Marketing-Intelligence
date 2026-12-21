CREATE OR REPLACE VIEW mart_booking_windows AS
SELECT
    hotel_type,
    season,
    lead_time_bucket,
    COUNT(*) AS bookings,
    MEDIAN(lead_time) AS median_lead_time,
    QUANTILE_CONT(lead_time, 0.25) AS lead_time_p25,
    QUANTILE_CONT(lead_time, 0.75) AS lead_time_p75,
    100.0 * SUM(is_canceled) / NULLIF(COUNT(*), 0) AS cancellation_rate_pct,
    AVG(CASE WHEN adr_issue = 'ok' THEN adr END) AS average_recorded_adr
FROM fact_bookings
WHERE eligible
GROUP BY 1, 2, 3;
