CREATE OR REPLACE VIEW mart_daily_arrivals AS
SELECT
    hotel_type,
    CAST(arrival_date AS DATE) AS arrival_date,
    COUNT(*) AS bookings,
    SUM(is_canceled) AS cancellations,
    SUM(CASE WHEN is_canceled = 0 THEN 1 ELSE 0 END) AS non_canceled_bookings,
    AVG(lead_time) AS average_lead_time,
    AVG(CASE WHEN adr_issue = 'ok' THEN adr END) AS average_recorded_adr,
    SUM(CASE WHEN is_canceled = 0 AND adr_issue = 'ok' THEN adr * stay_nights ELSE 0 END) AS estimated_booking_value
FROM fact_bookings
WHERE eligible
GROUP BY 1, 2;

CREATE OR REPLACE VIEW mart_daily_booking_creation AS
SELECT
    hotel_type,
    CAST(booking_date AS DATE) AS booking_date,
    COUNT(*) AS bookings,
    SUM(is_canceled) AS cancellations
FROM fact_bookings
WHERE eligible AND booking_date_observed
GROUP BY 1, 2;

CREATE OR REPLACE VIEW kpi_monthly_arrivals AS
SELECT
    hotel_type,
    DATE_TRUNC('month', arrival_date) AS arrival_month,
    COUNT(*) AS bookings,
    SUM(is_canceled) AS cancellations,
    100.0 * SUM(is_canceled) / NULLIF(COUNT(*), 0) AS cancellation_rate_pct,
    AVG(lead_time) AS average_lead_time,
    AVG(CASE WHEN adr_issue = 'ok' THEN adr END) AS average_recorded_adr,
    SUM(CASE WHEN is_canceled = 0 AND adr_issue = 'ok' THEN adr * stay_nights ELSE 0 END) AS estimated_booking_value
FROM fact_bookings
WHERE eligible
GROUP BY 1, 2;
