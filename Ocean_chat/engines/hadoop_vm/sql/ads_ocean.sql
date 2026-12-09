-- ============================================================
-- 四库改造 · ④ ads_ocean 应用层（6张指标表，从四库新链路重算）
-- 对齐需求分析文档4.6节 4核心指标 + 我们附加2剖面指标
-- 用 spark-sql 执行（与之前ADS一致，速度快）
-- ============================================================
CREATE DATABASE IF NOT EXISTS ads_ocean;

USE ads_ocean;

-- 指标1：海表温度年度趋势
CREATE TABLE IF NOT EXISTS temp_annual_trend (
  year INT COMMENT '年份',
  avg_temp DOUBLE COMMENT '年度平均温度(℃)',
  min_temp DOUBLE COMMENT '年度最低温度',
  max_temp DOUBLE COMMENT '年度最高温度',
  grid_count BIGINT COMMENT '有效格点数量'
) STORED AS ORC;

INSERT OVERWRITE TABLE temp_annual_trend
SELECT year, avg_temp, min_temp, max_temp, grid_count
FROM dws_ocean.temp_yearly
ORDER BY year;

-- 指标2：渔船作业类型分布
CREATE TABLE IF NOT EXISTS vessel_type_distribution (
  vessel_class STRING COMMENT '作业类型',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE vessel_type_distribution
SELECT
  vessel_class,
  COUNT(DISTINCT mmsi) AS vessel_count,
  ROUND(AVG(vessel_length), 2) AS avg_length,
  ROUND(AVG(engine_power), 2) AS avg_power,
  ROUND(AVG(tonnage), 2) AS avg_tonnage
FROM dwd_ocean.fishing_vessels_dedup
WHERE vessel_class IS NOT NULL
GROUP BY vessel_class
ORDER BY vessel_count DESC;

-- 指标3：船旗国Top20
CREATE TABLE IF NOT EXISTS flag_ranking_top20 (
  flag STRING COMMENT '船旗国',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)'
) STORED AS ORC;

INSERT OVERWRITE TABLE flag_ranking_top20
SELECT
  flag,
  COUNT(DISTINCT mmsi) AS vessel_count
FROM dwd_ocean.fishing_vessels_dedup
WHERE flag IS NOT NULL AND flag != 'UNKNOWN'
GROUP BY flag
ORDER BY vessel_count DESC
LIMIT 20;

-- 指标4：渔船规模年度变化
CREATE TABLE IF NOT EXISTS vessel_size_trend (
  year INT COMMENT '年份',
  vessel_count BIGINT COMMENT '渔船数量(唯一MMSI)',
  avg_length DOUBLE COMMENT '平均船长(米)',
  avg_power DOUBLE COMMENT '平均功率(千瓦)',
  avg_tonnage DOUBLE COMMENT '平均吨位'
) STORED AS ORC;

INSERT OVERWRITE TABLE vessel_size_trend
SELECT year, vessel_count, avg_length, avg_power, avg_tonnage
FROM dws_ocean.vessel_yearly
ORDER BY year;

-- 附加指标5：温度剖面分层统计
CREATE TABLE IF NOT EXISTS temp_profile_layer_stats (
  section STRING COMMENT '断面',
  layer STRING COMMENT '深度层',
  avg_temp DOUBLE, min_temp DOUBLE, max_temp DOUBLE,
  cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE temp_profile_layer_stats
SELECT section, layer, avg_temp, min_temp, max_temp, cnt
FROM dws_ocean.temp_profile_layer
ORDER BY section, layer;

-- 附加指标6：盐度剖面分层统计
CREATE TABLE IF NOT EXISTS salinity_profile_layer_stats (
  section STRING COMMENT '断面',
  layer STRING COMMENT '深度层',
  avg_salinity DOUBLE, min_salinity DOUBLE, max_salinity DOUBLE,
  cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE salinity_profile_layer_stats
SELECT section, layer, avg_salinity, min_salinity, max_salinity, cnt
FROM dws_ocean.salinity_profile_layer
ORDER BY section, layer;

-- ========== 质控：6表行数 ==========
SELECT 'temp_annual_trend' AS tbl, COUNT(*) AS cnt FROM temp_annual_trend
UNION ALL SELECT 'vessel_type_distribution', COUNT(*) FROM vessel_type_distribution
UNION ALL SELECT 'flag_ranking_top20', COUNT(*) FROM flag_ranking_top20
UNION ALL SELECT 'vessel_size_trend', COUNT(*) FROM vessel_size_trend
UNION ALL SELECT 'temp_profile_layer_stats', COUNT(*) FROM temp_profile_layer_stats
UNION ALL SELECT 'salinity_profile_layer_stats', COUNT(*) FROM salinity_profile_layer_stats;
