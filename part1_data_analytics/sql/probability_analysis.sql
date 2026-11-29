WITH totals AS
(
    SELECT COUNT(*) AS total_rows
    FROM traffic
)

SELECT

    ROUND(
        SUM(
            CASE
                WHEN traffic_volume > 5500 THEN 1
                ELSE 0
            END
        ) * 1.0 /
        total_rows,
        4
    ) AS p_congestion,

    ROUND(
        SUM(
            CASE
                WHEN weather_main = 'Clear' THEN 1
                ELSE 0
            END
        ) * 1.0 /
        total_rows,
        4
    ) AS p_clear_weather,

    ROUND(
        SUM(
            CASE
                WHEN traffic_volume > 5500
                     AND weather_main = 'Clear'
                THEN 1
                ELSE 0
            END
        ) * 1.0 /
        total_rows,
        4
    ) AS p_congestion_and_clear

FROM traffic,
     totals;

SELECT

ROUND(
(
SELECT COUNT(*)
FROM traffic
WHERE traffic_volume > 5500
AND weather_main='Clear'
)

*1.0

/

(
SELECT COUNT(*)
FROM traffic
WHERE traffic_volume > 5500
),

4

) AS p_clear_given_congestion,

ROUND(
(
SELECT COUNT(*)
FROM traffic
WHERE traffic_volume > 5500
AND temp > 292
)

*1.0

/

(
SELECT COUNT(*)
FROM traffic
WHERE traffic_volume > 5500
),

4

) AS p_high_temp_given_congestion;