-- =====================================================
-- File: database_validation.sql
-- Purpose: Validate successful load
-- =====================================================

-- Row count
SELECT COUNT(*) AS total_rows
FROM traffic;

-- Column metadata
PRAGMA table_info(traffic);

-- Missing values
SELECT
    SUM(CASE WHEN holiday IS NULL THEN 1 ELSE 0 END) AS holiday_nulls,
    SUM(CASE WHEN temp IS NULL THEN 1 ELSE 0 END) AS temp_nulls,
    SUM(CASE WHEN rain_1h IS NULL THEN 1 ELSE 0 END) AS rain_nulls,
    SUM(CASE WHEN snow_1h IS NULL THEN 1 ELSE 0 END) AS snow_nulls,
    SUM(CASE WHEN clouds_all IS NULL THEN 1 ELSE 0 END) AS clouds_nulls,
    SUM(CASE WHEN weather_main IS NULL THEN 1 ELSE 0 END) AS weather_main_nulls,
    SUM(CASE WHEN weather_description IS NULL THEN 1 ELSE 0 END) AS weather_desc_nulls,
    SUM(CASE WHEN date_time IS NULL THEN 1 ELSE 0 END) AS dt_nulls,
    SUM(CASE WHEN traffic_volume IS NULL THEN 1 ELSE 0 END) AS traffic_nulls
FROM traffic;

-- Year distribution
SELECT
    strftime('%Y', date_time) AS year,
    COUNT(*) AS record_count
FROM traffic
GROUP BY year
ORDER BY year;

-- Exact duplicate check
SELECT COUNT(*) AS duplicate_rows
FROM (
    SELECT
        holiday,
        temp,
        rain_1h,
        snow_1h,
        clouds_all,
        weather_main,
        weather_description,
        date_time,
        traffic_volume,
        COUNT(*) cnt
    FROM traffic
    GROUP BY
        holiday,
        temp,
        rain_1h,
        snow_1h,
        clouds_all,
        weather_main,
        weather_description,
        date_time,
        traffic_volume
    HAVING COUNT(*) > 1
);

-- Invalid temperatures
SELECT COUNT(*) AS zero_kelvin_records
FROM traffic
WHERE temp = 0;

-- Extreme rainfall
SELECT COUNT(*) AS rainfall_outliers
FROM traffic
WHERE rain_1h > 9000;