
WITH stats AS
(
    SELECT
        AVG(temp) AS mean_temp,
        AVG(traffic_volume) AS mean_traffic
    FROM traffic
),

calc AS
(
    SELECT
        (temp - mean_temp) *
        (traffic_volume - mean_traffic) AS numerator,

        (temp - mean_temp) *
        (temp - mean_temp) AS temp_sq,

        (traffic_volume - mean_traffic) *
        (traffic_volume - mean_traffic) AS traffic_sq

    FROM traffic,
         stats
)

SELECT
    ROUND(
        SUM(numerator) /
        SQRT(
            SUM(temp_sq) *
            SUM(traffic_sq)
        ),
        4
    ) AS pearson_correlation
FROM calc;