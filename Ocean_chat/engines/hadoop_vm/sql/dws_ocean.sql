-- ============================================================
-- 四库改造 · ③ dws_ocean 汇总层（6张ORC内表，年度主题汇总）
-- 对齐需求分析文档4.6节：6张年度汇总表
-- ============================================================
CREATE DATABASE IF NOT EXISTS dws_ocean;

USE dws_ocean;

-- 1. 温度年度汇总
CREATE TABLE IF NOT EXISTS temp_yearly
STORED AS ORC
AS
SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
       ROUND(AVG(value), 4) AS avg_temp,
       ROUND(MIN(value), 4) AS min_temp,
       ROUND(MAX(value), 4) AS max_temp,
       COUNT(*) AS grid_count
FROM dwd_ocean.temperature_clean
WHERE value IS NOT NULL
GROUP BY SUBSTR(time_month, 1, 4);

-- 2. 盐度年度汇总
CREATE TABLE IF NOT EXISTS salinity_yearly
STORED AS ORC
AS
SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
       ROUND(AVG(value), 4) AS avg_salinity,
       ROUND(MIN(value), 4) AS min_salinity,
       ROUND(MAX(value), 4) AS max_salinity,
       COUNT(*) AS grid_count
FROM dwd_ocean.salinity_clean
WHERE value IS NOT NULL
GROUP BY SUBSTR(time_month, 1, 4);

-- 3. 热含量年度汇总
CREATE TABLE IF NOT EXISTS heat_content_yearly
STORED AS ORC
AS
SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
       ROUND(AVG(value), 4) AS avg_heat_content,
       ROUND(MIN(value), 4) AS min_heat_content,
       ROUND(MAX(value), 4) AS max_heat_content,
       COUNT(*) AS grid_count
FROM dwd_ocean.heat_content_clean
WHERE value IS NOT NULL
GROUP BY SUBSTR(time_month, 1, 4);

-- 4. 海流年度汇总（u/v分量）
CREATE TABLE IF NOT EXISTS ocean_current_yearly
STORED AS ORC
AS
SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
       ROUND(AVG(u), 4) AS avg_u,
       ROUND(AVG(v), 4) AS avg_v,
       COUNT(*) AS grid_count
FROM dwd_ocean.ocean_current_clean
GROUP BY SUBSTR(time_month, 1, 4);

-- 5. 溶解氧年度汇总
CREATE TABLE IF NOT EXISTS dissolved_oxygen_yearly
STORED AS ORC
AS
SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
       ROUND(AVG(value), 4) AS avg_oxygen,
       ROUND(MIN(value), 4) AS min_oxygen,
       ROUND(MAX(value), 4) AS max_oxygen,
       COUNT(*) AS grid_count
FROM dwd_ocean.dissolved_oxygen_clean
WHERE value IS NOT NULL
GROUP BY SUBSTR(time_month, 1, 4);

-- 6. 渔船年度汇总（去重表口径）
CREATE TABLE IF NOT EXISTS vessel_yearly
STORED AS ORC
AS
SELECT year,
       COUNT(DISTINCT mmsi) AS vessel_count,
       ROUND(AVG(vessel_length), 2) AS avg_length,
       ROUND(AVG(engine_power), 2) AS avg_power,
       ROUND(AVG(tonnage), 2) AS avg_tonnage
FROM dwd_ocean.fishing_vessels_dedup
GROUP BY year;

-- 7. 温度剖面分层汇总（附加，对应ADS剖面指标）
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

-- 8. 盐度剖面分层汇总（附加）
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

-- ========== 质控：8表行数 ==========
SELECT 'temp_yearly' AS tbl, COUNT(*) AS cnt FROM temp_yearly
UNION ALL SELECT 'salinity_yearly', COUNT(*) FROM salinity_yearly
UNION ALL SELECT 'heat_content_yearly', COUNT(*) FROM heat_content_yearly
UNION ALL SELECT 'ocean_current_yearly', COUNT(*) FROM ocean_current_yearly
UNION ALL SELECT 'dissolved_oxygen_yearly', COUNT(*) FROM dissolved_oxygen_yearly
UNION ALL SELECT 'vessel_yearly', COUNT(*) FROM vessel_yearly
UNION ALL SELECT 'temp_profile_layer', COUNT(*) FROM temp_profile_layer
UNION ALL SELECT 'salinity_profile_layer', COUNT(*) FROM salinity_profile_layer;
