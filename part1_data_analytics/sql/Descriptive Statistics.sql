WITH stats AS
(
    SELECT
        AVG(traffic_volume) AS mean_value
    FROM traffic
)

SELECT
    ROUND(
        AVG(
            (traffic_volume - mean_value) *
            (traffic_volume - mean_value)
        ),
        2
    ) AS variance,

    ROUND(
        SQRT(
            AVG(
                (traffic_volume - mean_value) *
                (traffic_volume - mean_value)
            )
        ),
        2
    ) AS standard_deviation
FROM traffic,
     stats;


WITH stats AS
(
    SELECT
        AVG(traffic_volume) AS mean_value
    FROM traffic
)

SELECT
    ROUND(
        AVG(
            (traffic_volume - mean_value) *
            (traffic_volume - mean_value)
        ),
        2
    ) AS variance,

    ROUND(
        SQRT(
            AVG(
                (traffic_volume - mean_value) *
                (traffic_volume - mean_value)
            )
        ),
        2
    ) AS standard_deviation
FROM traffic,
     stats;