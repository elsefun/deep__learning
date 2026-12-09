-- ============================================================
-- 实验五 · DWS 层（汇总数据层）：轻聚合，为 ADS 指标提供原料
-- 来源：dwd_*（已清洗明细）  输出：4 张汇总表
-- ============================================================

-- ---------- 1. 温度年度汇总（指标1原料） ----------
CREATE TABLE IF NOT EXISTS ocean.dws_temp_year (
  year STRING,
  avg_temp DOUBLE,
  min_temp DOUBLE,
  max_temp DOUBLE,
  grid_count BIGINT
);
INSERT INTO ocean.dws_temp_year
SELECT substr(time_month, 1, 4) AS year,
       AVG(value) AS avg_temp,
       MIN(value) AS min_temp,
       MAX(value) AS max_temp,
       COUNT(*) AS grid_count
FROM ocean.dwd_temperature
GROUP BY substr(time_month, 1, 4);

-- ---------- 2. 渔船类型汇总（指标2原料） ----------
CREATE TABLE IF NOT EXISTS ocean.dws_vessel_class (
  vessel_class STRING,
  count BIGINT,
  avg_length DOUBLE,
  avg_power DOUBLE,
  avg_tonnage DOUBLE
);
INSERT INTO ocean.dws_vessel_class
SELECT vessel_class,
       COUNT(*) AS count,
       AVG(length_m) AS avg_length,
       AVG(engine_power_kw) AS avg_power,
       AVG(tonnage_gt) AS avg_tonnage
FROM ocean.dwd_fishing_vessels
GROUP BY vessel_class;

-- ---------- 3. 渔船年度汇总（指标4原料） ----------
CREATE TABLE IF NOT EXISTS ocean.dws_vessel_year (
  year INT,
  count BIGINT,
  avg_length DOUBLE,
  avg_power DOUBLE,
  avg_tonnage DOUBLE
);
INSERT INTO ocean.dws_vessel_year
SELECT year,
       COUNT(*) AS count,
       AVG(length_m) AS avg_length,
       AVG(engine_power_kw) AS avg_power,
       AVG(tonnage_gt) AS avg_tonnage
FROM ocean.dwd_fishing_vessels
GROUP BY year;

-- ---------- 4. 船旗国汇总（指标3原料） ----------
CREATE TABLE IF NOT EXISTS ocean.dws_flag_count (
  flag_gfw STRING,
  count BIGINT
);
INSERT INTO ocean.dws_flag_count
SELECT flag_gfw, COUNT(*) AS count
FROM ocean.dwd_fishing_vessels
GROUP BY flag_gfw;

-- ============================================================
-- 质量控制：4 张 DWS 表全量输出（小表，直接核对）
-- ============================================================
SELECT 'dws_temp_year' AS tbl, COUNT(*) AS cnt FROM ocean.dws_temp_year
UNION ALL
SELECT 'dws_vessel_class', COUNT(*) FROM ocean.dws_vessel_class
UNION ALL
SELECT 'dws_vessel_year', COUNT(*) FROM ocean.dws_vessel_year
UNION ALL
SELECT 'dws_flag_count', COUNT(*) FROM ocean.dws_flag_count;
