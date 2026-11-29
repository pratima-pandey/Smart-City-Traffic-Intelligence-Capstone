SELECT
    holiday,
    strftime('%Y', date_time) AS year,
    ROUND(AVG(temp),2) AS avg_temperature_kelvin,
    COUNT(*) AS observations
FROM traffic
WHERE holiday IN
(
    'New Years Day',
    'Labor Day'
)
AND strftime('%Y', date_time) IN
(
    '2015',
    '2016',
    '2017'
)
GROUP BY holiday, year
ORDER BY holiday, year;