-- ============================================================
-- 四库改造 · ② dwd_ocean 明细清洗层（9张ORC内表，CTAS）
-- 对齐实训手册06分册官方清洗SQL + 需求分析文档4.5节
-- ============================================================
CREATE DATABASE IF NOT EXISTS dwd_ocean;

USE dwd_ocean;

-- 1. 渔船属性清洗表（官方：COALESCE合并三旗/船长/吨位 + 滤置信度/无类型/船长异常）
CREATE TABLE IF NOT EXISTS fishing_vessels_clean
STORED AS ORC
AS
SELECT
  mmsi, year,
  COALESCE(flag_gfw, flag_ais, flag_reg, 'UNKNOWN') AS flag,
  vessel_class, vessel_class_score,
  COALESCE(length_m, self_reported_length_m) AS vessel_length,
  COALESCE(engine_power_kw, -1) AS engine_power,
  COALESCE(tonnage_gt, tonnage_gt_registry) AS tonnage
FROM ods_ocean.fishing_vessels
WHERE vessel_class_score >= 0.8
  AND vessel_class IS NOT NULL
  AND (length_m IS NULL OR (length_m >= 5 AND length_m <= 200));

-- 2. 渔船属性去重表（官方：按 mmsi+year 分组取置信度最高）
CREATE TABLE IF NOT EXISTS fishing_vessels_dedup
STORED AS ORC
AS
SELECT mmsi, year, flag, vessel_class, vessel_class_score,
       vessel_length, engine_power, tonnage
FROM (
  SELECT *,
    ROW_NUMBER() OVER (PARTITION BY mmsi, year ORDER BY vessel_class_score DESC) AS rn
  FROM fishing_vessels_clean
) t
WHERE rn = 1;

-- 3-7. 5张格点清洗表（物理合理范围）
CREATE TABLE IF NOT EXISTS temperature_clean
STORED AS ORC
AS
SELECT time_month, lat, lon, value
FROM ods_ocean.temperature_grid
WHERE value IS NOT NULL AND value BETWEEN -2 AND 35;

CREATE TABLE IF NOT EXISTS salinity_clean
STORED AS ORC
AS
SELECT time_month, lat, lon, value
FROM ods_ocean.salinity_grid
WHERE value IS NOT NULL AND value BETWEEN 0 AND 45;

CREATE TABLE IF NOT EXISTS heat_content_clean
STORED AS ORC
AS
SELECT time_month, lat, lon, value
FROM ods_ocean.heat_content_grid
WHERE value IS NOT NULL AND value BETWEEN -1e10 AND 1e11;

CREATE TABLE IF NOT EXISTS ocean_current_clean
STORED AS ORC
AS
SELECT time_month, lat, lon, u, v
FROM ods_ocean.ocean_current_grid
WHERE (u IS NOT NULL OR v IS NOT NULL)
  AND (u IS NULL OR (u >= -5 AND u <= 5))
  AND (v IS NULL OR (v >= -5 AND v <= 5));

CREATE TABLE IF NOT EXISTS dissolved_oxygen_clean
STORED AS ORC
AS
SELECT time_month, lat, lon, value
FROM ods_ocean.dissolved_oxygen_grid
WHERE value IS NOT NULL AND value BETWEEN 0 AND 500;

-- 8-9. 2张剖面清洗表（合并两断面）
CREATE TABLE IF NOT EXISTS temp_profile_clean
STORED AS ORC
AS
SELECT '130E' AS section, lat AS coord, depth, value
FROM ods_ocean.temp_profile_lon130
WHERE value IS NOT NULL AND value BETWEEN -2 AND 35
UNION ALL
SELECT '30N' AS section, lon AS coord, depth, value
FROM ods_ocean.temp_profile_lat30
WHERE value IS NOT NULL AND value BETWEEN -2 AND 35;

CREATE TABLE IF NOT EXISTS salinity_profile_clean
STORED AS ORC
AS
SELECT '130E' AS section, lat AS coord, depth, value
FROM ods_ocean.salinity_profile_lon130
WHERE value IS NOT NULL AND value BETWEEN 0 AND 45
UNION ALL
SELECT '30N' AS section, lon AS coord, depth, value
FROM ods_ocean.salinity_profile_lat30
WHERE value IS NOT NULL AND value BETWEEN 0 AND 45;

-- ========== 质控：9表行数 ==========
SELECT 'fishing_vessels_clean' AS tbl, COUNT(*) AS cnt FROM fishing_vessels_clean
UNION ALL SELECT 'fishing_vessels_dedup', COUNT(*) FROM fishing_vessels_dedup
UNION ALL SELECT 'temperature_clean', COUNT(*) FROM temperature_clean
UNION ALL SELECT 'salinity_clean', COUNT(*) FROM salinity_clean
UNION ALL SELECT 'heat_content_clean', COUNT(*) FROM heat_content_clean
UNION ALL SELECT 'ocean_current_clean', COUNT(*) FROM ocean_current_clean
UNION ALL SELECT 'dissolved_oxygen_clean', COUNT(*) FROM dissolved_oxygen_clean
UNION ALL SELECT 'temp_profile_clean', COUNT(*) FROM temp_profile_clean
UNION ALL SELECT 'salinity_profile_clean', COUNT(*) FROM salinity_profile_clean;
