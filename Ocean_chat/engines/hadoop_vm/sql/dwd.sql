-- ============================================================
-- 实验五 · DWD 层（明细数据层）：清洗 + 全量明细
-- 规则：温度 -2~35℃ 过滤 / 热含量 >=0 过滤 / 其余全量拷贝
-- 质量控制：末尾 count 核对
-- ============================================================

-- ---------- 1. DWD 温度（滤 < -2℃ 与 > 35℃） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_temperature (
  time_month STRING,
  lat DOUBLE,
  lon DOUBLE,
  value DOUBLE
);
INSERT INTO ocean.dwd_temperature
SELECT time_month, lat, lon, value
FROM ocean.ods_temperature
WHERE value BETWEEN -2 AND 35;

-- ---------- 2. DWD 盐度（无异常，全量） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_salinity (
  time_month STRING,
  lat DOUBLE,
  lon DOUBLE,
  value DOUBLE
);
INSERT INTO ocean.dwd_salinity
SELECT time_month, lat, lon, value
FROM ocean.ods_salinity;

-- ---------- 3. DWD 热含量（滤负值） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_heat_content (
  time_month STRING,
  lat DOUBLE,
  lon DOUBLE,
  value DOUBLE
);
INSERT INTO ocean.dwd_heat_content
SELECT time_month, lat, lon, value
FROM ocean.ods_heat_content
WHERE value >= 0;

-- ---------- 4. DWD 海流（无异常，全量） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_ocean_current (
  time_month STRING,
  lat DOUBLE,
  lon DOUBLE,
  u DOUBLE,
  v DOUBLE
);
INSERT INTO ocean.dwd_ocean_current
SELECT time_month, lat, lon, u, v
FROM ocean.ods_ocean_current;

-- ---------- 5. DWD 溶解氧（无异常，全量） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_dissolved_oxygen (
  time_month STRING,
  lat DOUBLE,
  lon DOUBLE,
  value DOUBLE
);
INSERT INTO ocean.dwd_dissolved_oxygen
SELECT time_month, lat, lon, value
FROM ocean.ods_dissolved_oxygen;

-- ---------- 6. DWD 渔船属性表（无空值无重复，全量） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_fishing_vessels (
  mmsi BIGINT,
  year INT,
  flag_ais STRING,
  flag_reg STRING,
  flag_gfw STRING,
  vessel_class STRING,
  vessel_class_score DOUBLE,
  self_reported_length_m DOUBLE,
  length_m DOUBLE,
  engine_power_kw DOUBLE,
  tonnage_gt DOUBLE,
  tonnage_gt_registry DOUBLE
);
INSERT INTO ocean.dwd_fishing_vessels
SELECT mmsi, year, flag_ais, flag_reg, flag_gfw, vessel_class, vessel_class_score,
       self_reported_length_m, length_m, engine_power_kw, tonnage_gt, tonnage_gt_registry
FROM ocean.ods_fishing_vessels;

-- ---------- 7. DWD 渔船逐日（无重复无0值，全量） ----------
CREATE TABLE IF NOT EXISTS ocean.dwd_fishing_daily (
  `date` STRING,
  cell_ll_lat DOUBLE,
  cell_ll_lon DOUBLE,
  mmsi BIGINT,
  hours DOUBLE,
  fishing_hours DOUBLE
);
INSERT INTO ocean.dwd_fishing_daily
SELECT `date`, cell_ll_lat, cell_ll_lon, mmsi, hours, fishing_hours
FROM ocean.ods_fishing_daily;

-- ============================================================
-- 质量控制：7 张 DWD 表行数核对
-- ============================================================
SELECT 'dwd_temperature' AS tbl, COUNT(*) AS cnt FROM ocean.dwd_temperature
UNION ALL
SELECT 'dwd_salinity', COUNT(*) FROM ocean.dwd_salinity
UNION ALL
SELECT 'dwd_heat_content', COUNT(*) FROM ocean.dwd_heat_content
UNION ALL
SELECT 'dwd_ocean_current', COUNT(*) FROM ocean.dwd_ocean_current
UNION ALL
SELECT 'dwd_dissolved_oxygen', COUNT(*) FROM ocean.dwd_dissolved_oxygen
UNION ALL
SELECT 'dwd_fishing_vessels', COUNT(*) FROM ocean.dwd_fishing_vessels
UNION ALL
SELECT 'dwd_fishing_daily', COUNT(*) FROM ocean.dwd_fishing_daily;
