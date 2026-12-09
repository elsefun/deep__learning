-- ============================================================
-- 四库改造 · ① ods_ocean 原始数据层（11张外表，映射HDFS数据不动）
-- 对齐需求分析文档4.5节 + 实训手册06分册官方表名
-- ============================================================
CREATE DATABASE IF NOT EXISTS ods_ocean;

USE ods_ocean;

-- 5张格点表（4列：time_month/lat/lon/value；海流5列含u,v）
CREATE EXTERNAL TABLE IF NOT EXISTS temperature_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temperature'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS salinity_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS heat_content_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/heat_content'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ocean_current_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, u DOUBLE, v DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/ocean_current'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS dissolved_oxygen_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/dissolved_oxygen'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 渔船2表
CREATE EXTERNAL TABLE IF NOT EXISTS fishing_vessels (
  mmsi BIGINT, year INT, flag_ais STRING, flag_reg STRING, flag_gfw STRING,
  vessel_class STRING, vessel_class_score DOUBLE, self_reported_length_m DOUBLE,
  length_m DOUBLE, engine_power_kw DOUBLE, tonnage_gt DOUBLE, tonnage_gt_registry DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/fishing_vessels'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS fishing_daily (
  `date` STRING, cell_ll_lat DOUBLE, cell_ll_lon DOUBLE, mmsi BIGINT,
  hours DOUBLE, fishing_hours DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/fishing_daily'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 4张剖面表（4列：lat/lon/depth/value）
CREATE EXTERNAL TABLE IF NOT EXISTS temp_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temp_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS temp_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temp_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS salinity_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS salinity_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ========== 质控：11表行数 ==========
SELECT 'temperature_grid' AS tbl, COUNT(*) AS cnt FROM temperature_grid
UNION ALL SELECT 'salinity_grid', COUNT(*) FROM salinity_grid
UNION ALL SELECT 'heat_content_grid', COUNT(*) FROM heat_content_grid
UNION ALL SELECT 'ocean_current_grid', COUNT(*) FROM ocean_current_grid
UNION ALL SELECT 'dissolved_oxygen_grid', COUNT(*) FROM dissolved_oxygen_grid
UNION ALL SELECT 'fishing_vessels', COUNT(*) FROM fishing_vessels
UNION ALL SELECT 'fishing_daily', COUNT(*) FROM fishing_daily
UNION ALL SELECT 'temp_profile_lon130', COUNT(*) FROM temp_profile_lon130
UNION ALL SELECT 'temp_profile_lat30', COUNT(*) FROM temp_profile_lat30
UNION ALL SELECT 'salinity_profile_lon130', COUNT(*) FROM salinity_profile_lon130
UNION ALL SELECT 'salinity_profile_lat30', COUNT(*) FROM salinity_profile_lat30;
