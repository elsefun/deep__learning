-- ads.sql ADS层 6 张指标表（对齐老师07分册，spark-sql 执行）
-- 4 主指标 FROM ocean.dwd_*（内联 COALESCE 对齐老师加工字段）+ 2 剖面附加 FROM ocean.dws_*

CREATE DATABASE IF NOT EXISTS ads_ocean;

-- ========== 指标1：海表温度年度趋势 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.temp_annual_trend (
  year INT COMMENT '年份',
  avg_temp DOUBLE COMMENT '年度平均温度(℃)',
  min_temp DOUBLE COMMENT '年度最低温度',
  max_temp DOUBLE COMMENT '年度最高温度',
  grid_count BIGINT COMMENT '有效格点数量'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.temp_annual_trend
SELECT
  CAST(SUBSTR(time_month, 1, 4) AS INT) AS year,
  ROUND(AVG(value), 4) AS avg_temp,
  ROUND(MIN(value), 4) AS min_temp,
  ROUND(MAX(value), 4) AS max_temp,
  COUNT(*) AS grid_count
FROM ocean.dwd_temperature
WHERE value IS NOT NULL
GROUP BY SUBSTR(time_month, 1, 4)
ORDER BY year;

-- ========== 指标2：渔船作业类型分布 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.vessel_type_distribution (
  vessel_class STRING COMMENT '作业类型',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.vessel_type_distribution
SELECT
  vessel_class,
  COUNT(DISTINCT mmsi) AS vessel_count,
  ROUND(AVG(COALESCE(length_m, self_reported_length_m)), 2) AS avg_length,
  ROUND(AVG(COALESCE(engine_power_kw, -1)), 2) AS avg_power,
  ROUND(AVG(COALESCE(tonnage_gt, tonnage_gt_registry)), 2) AS avg_tonnage
FROM ocean.dwd_fishing_vessels
WHERE vessel_class IS NOT NULL
GROUP BY vessel_class
ORDER BY vessel_count DESC;

-- ========== 指标3：船旗国Top20 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.flag_ranking_top20 (
  flag STRING COMMENT '船旗国',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.flag_ranking_top20
SELECT
  flag_gfw AS flag,
  COUNT(DISTINCT mmsi) AS vessel_count
FROM ocean.dwd_fishing_vessels
WHERE flag_gfw IS NOT NULL AND flag_gfw != 'UNKNOWN'
GROUP BY flag_gfw
ORDER BY vessel_count DESC
LIMIT 20;

-- ========== 指标4：渔船规模年度变化 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.vessel_size_trend (
  year INT COMMENT '年份',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.vessel_size_trend
SELECT
  year,
  COUNT(DISTINCT mmsi) AS vessel_count,
  ROUND(AVG(COALESCE(length_m, self_reported_length_m)), 2) AS avg_length,
  ROUND(AVG(COALESCE(engine_power_kw, -1)), 2) AS avg_power,
  ROUND(AVG(COALESCE(tonnage_gt, tonnage_gt_registry)), 2) AS avg_tonnage
FROM ocean.dwd_fishing_vessels
WHERE COALESCE(length_m, self_reported_length_m) > 0 AND COALESCE(engine_power_kw, -1) > 0
GROUP BY year
ORDER BY year;

-- ========== 指标5：温度断面垂直结构 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.temp_profile_layer_stats (
  section STRING COMMENT '断面（130E=沿130°E，30N=沿30°N）',
  layer STRING COMMENT '深度分层',
  avg_temp DOUBLE COMMENT '平均温度(℃)',
  min_temp DOUBLE COMMENT '最低温度',
  max_temp DOUBLE COMMENT '最高温度',
  cnt BIGINT COMMENT '格点数'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.temp_profile_layer_stats
SELECT section, layer, avg_temp, min_temp, max_temp, cnt
FROM ocean.dws_temp_profile_layer
ORDER BY section, layer;

-- ========== 指标6：盐度断面垂直结构 ==========
CREATE TABLE IF NOT EXISTS ads_ocean.salinity_profile_layer_stats (
  section STRING COMMENT '断面（130E=沿130°E，30N=沿30°N）',
  layer STRING COMMENT '深度分层',
  avg_salinity DOUBLE COMMENT '平均盐度(g/kg)',
  min_salinity DOUBLE COMMENT '最低盐度',
  max_salinity DOUBLE COMMENT '最高盐度',
  cnt BIGINT COMMENT '格点数'
) STORED AS ORC;

INSERT OVERWRITE TABLE ads_ocean.salinity_profile_layer_stats
SELECT section, layer, avg_salinity, min_salinity, max_salinity, cnt
FROM ocean.dws_salinity_profile_layer
ORDER BY section, layer;

-- ========== 质控：6 表行数 + 指标1/4 抽样 ==========
SELECT 'temp_annual_trend' AS tbl, COUNT(*) AS cnt FROM ads_ocean.temp_annual_trend
UNION ALL SELECT 'vessel_type_distribution', COUNT(*) FROM ads_ocean.vessel_type_distribution
UNION ALL SELECT 'flag_ranking_top20', COUNT(*) FROM ads_ocean.flag_ranking_top20
UNION ALL SELECT 'vessel_size_trend', COUNT(*) FROM ads_ocean.vessel_size_trend
UNION ALL SELECT 'temp_profile_layer_stats', COUNT(*) FROM ads_ocean.temp_profile_layer_stats
UNION ALL SELECT 'salinity_profile_layer_stats', COUNT(*) FROM ads_ocean.salinity_profile_layer_stats;

SELECT '--- temp_annual_trend ---' AS info;
SELECT * FROM ads_ocean.temp_annual_trend ORDER BY year;
SELECT '--- vessel_type_distribution top5 ---' AS info;
SELECT * FROM ads_ocean.vessel_type_distribution LIMIT 5;
SELECT '--- flag_ranking_top20 top5 ---' AS info;
SELECT * FROM ads_ocean.flag_ranking_top20 LIMIT 5;
SELECT '--- vessel_size_trend ---' AS info;
SELECT * FROM ads_ocean.vessel_size_trend ORDER BY year;
SELECT '--- temp_profile_layer_stats ---' AS info;
SELECT * FROM ads_ocean.temp_profile_layer_stats ORDER BY section, layer;
