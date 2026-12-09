-- ============================================================
-- Ocean warehouse / ADS layer
-- 6 managed ORC indicator tables.
--
-- Execute with Hive 2.3.7 by default:
--   hive --hivevar ... -f ads.sql
--
-- Spark is optional. Only use it if its Hive metastore client is
-- configured for Hive 2.3.7. Spark 2.4.8 defaults to Hive 1.2.1 and
-- can downgrade hive_metadata.VERSION to 1.2.0, after which Hive 2.3.7
-- refuses to start with a schema-version mismatch.
--
-- ADS reads DWS for the four ocean indicators. The two vessel
-- indicators still need DWD detail because the current DWS layer
-- has only annual vessel counts, not type/flag dimensions.
-- ============================================================

CREATE DATABASE IF NOT EXISTS ${hivevar:ads_db};

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.temp_annual_trend (
  year INT COMMENT '年份',
  avg_temp DOUBLE COMMENT '年度平均温度(℃)',
  min_temp DOUBLE COMMENT '年度最低温度',
  max_temp DOUBLE COMMENT '年度最高温度',
  grid_count BIGINT COMMENT '有效格点数量'
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.temp_annual_trend
SELECT year, avg_temp, min_temp, max_temp, grid_count
FROM ${hivevar:dws_db}.temp_yearly
ORDER BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.vessel_type_distribution (
  vessel_class STRING COMMENT '作业类型',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.vessel_type_distribution
SELECT
  vessel_class,
  COUNT(DISTINCT mmsi) AS vessel_count,
  ROUND(AVG(vessel_length), 2) AS avg_length,
  ROUND(AVG(engine_power), 2) AS avg_power,
  ROUND(AVG(tonnage), 2) AS avg_tonnage
FROM ${hivevar:dwd_db}.fishing_vessels_dedup
WHERE vessel_class IS NOT NULL
GROUP BY vessel_class
ORDER BY vessel_count DESC;

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.flag_ranking_top20 (
  flag STRING COMMENT '船旗国',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)'
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.flag_ranking_top20
SELECT
  flag,
  COUNT(DISTINCT mmsi) AS vessel_count
FROM ${hivevar:dwd_db}.fishing_vessels_dedup
WHERE flag IS NOT NULL AND flag != 'UNKNOWN'
GROUP BY flag
ORDER BY vessel_count DESC
LIMIT ${hivevar:flag_top_n};

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.vessel_size_trend (
  year INT COMMENT '年份',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.vessel_size_trend
SELECT year, vessel_count, avg_length, avg_power, avg_tonnage
FROM ${hivevar:dws_db}.vessel_yearly
ORDER BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.temp_profile_layer_stats (
  section STRING COMMENT '断面',
  layer STRING COMMENT '深度层',
  avg_temp DOUBLE, min_temp DOUBLE, max_temp DOUBLE,
  cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.temp_profile_layer_stats
SELECT section, layer, avg_temp, min_temp, max_temp, cnt
FROM ${hivevar:dws_db}.temp_profile_layer
ORDER BY section, layer;

CREATE TABLE IF NOT EXISTS ${hivevar:ads_db}.salinity_profile_layer_stats (
  section STRING COMMENT '断面',
  layer STRING COMMENT '深度层',
  avg_salinity DOUBLE, min_salinity DOUBLE, max_salinity DOUBLE,
  cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:ads_db}.salinity_profile_layer_stats
SELECT section, layer, avg_salinity, min_salinity, max_salinity, cnt
FROM ${hivevar:dws_db}.salinity_profile_layer
ORDER BY section, layer;

-- ADS row counts.
SELECT 'temp_annual_trend' AS tbl, COUNT(*) AS cnt FROM ${hivevar:ads_db}.temp_annual_trend
UNION ALL SELECT 'vessel_type_distribution', COUNT(*) FROM ${hivevar:ads_db}.vessel_type_distribution
UNION ALL SELECT 'flag_ranking_top20', COUNT(*) FROM ${hivevar:ads_db}.flag_ranking_top20
UNION ALL SELECT 'vessel_size_trend', COUNT(*) FROM ${hivevar:ads_db}.vessel_size_trend
UNION ALL SELECT 'temp_profile_layer_stats', COUNT(*) FROM ${hivevar:ads_db}.temp_profile_layer_stats
UNION ALL SELECT 'salinity_profile_layer_stats', COUNT(*) FROM ${hivevar:ads_db}.salinity_profile_layer_stats;
