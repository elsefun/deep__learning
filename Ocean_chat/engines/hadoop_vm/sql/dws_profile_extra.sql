-- 补建 dws_ocean 剖面分层2表
CREATE DATABASE IF NOT EXISTS dws_ocean;
USE dws_ocean;

CREATE TABLE IF NOT EXISTS temp_profile_layer
STORED AS ORC
AS
SELECT
  section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END AS layer,
  ROUND(AVG(value), 4) AS avg_temp,
  ROUND(MIN(value), 4) AS min_temp,
  ROUND(MAX(value), 4) AS max_temp,
  COUNT(*) AS cnt
FROM dwd_ocean.temp_profile_clean
WHERE value IS NOT NULL
GROUP BY section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END;

CREATE TABLE IF NOT EXISTS salinity_profile_layer
STORED AS ORC
AS
SELECT
  section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END AS layer,
  ROUND(AVG(value), 4) AS avg_salinity,
  ROUND(MIN(value), 4) AS min_salinity,
  ROUND(MAX(value), 4) AS max_salinity,
  COUNT(*) AS cnt
FROM dwd_ocean.salinity_profile_clean
WHERE value IS NOT NULL
GROUP BY section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END;

SELECT 'temp_profile_layer' AS tbl, COUNT(*) AS cnt FROM temp_profile_layer
UNION ALL SELECT 'salinity_profile_layer', COUNT(*) FROM salinity_profile_layer;
