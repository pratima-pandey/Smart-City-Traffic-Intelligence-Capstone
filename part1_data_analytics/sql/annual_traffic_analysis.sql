-- =====================================================
-- Annual Traffic Volume Analysis
-- =====================================================

-- Annual traffic totals

SELECT
    strftime('%Y', date_time) AS year,
    SUM(traffic_volume) AS total_traffic_volume
FROM traffic
WHERE strftime('%Y', date_time) IN
(
    '2012',
    '2013',
    '2014',
    '2015',
    '2016',
    '2017'
)
GROUP BY year
ORDER BY year;

WITH yearly_totals AS
(
    SELECT
        strftime('%Y', date_time) AS year,
        SUM(traffic_volume) AS total_traffic_volume
    FROM traffic
    WHERE strftime('%Y', date_time) IN
    (
        '2012',
        '2013',
        '2014',
        '2015',
        '2016',
        '2017'
    )
    GROUP BY year
)

SELECT
    year,
    total_traffic_volume,

    total_traffic_volume -
    LAG(total_traffic_volume)
    OVER (ORDER BY year)
    AS absolute_change,

    ROUND(
        (
            (total_traffic_volume -
             LAG(total_traffic_volume)
             OVER (ORDER BY year))
            * 100.0
        ) /
        LAG(total_traffic_volume)
        OVER (ORDER BY year),
        2
    ) AS percent_change
FROM yearly_totals
ORDER BY year;