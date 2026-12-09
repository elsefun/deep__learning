-- ============================================
-- 实验六 ODS 层建表（7 张外部表，指向已上传的 HDFS）
-- 在 hadoop1 上执行: hive -f /app/data/sql/ods.sql
-- ============================================
CREATE DATABASE IF NOT EXISTS ocean;

-- 1. 温度格点
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_temperature (
  time_month STRING,
  lat        DOUBLE,
  lon        DOUBLE,
  value      DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temperature'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 2. 盐度格点
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_salinity (
  time_month STRING,
  lat        DOUBLE,
  lon        DOUBLE,
  value      DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 3. 热含量格点
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_heat_content (
  time_month STRING,
  lat        DOUBLE,
  lon        DOUBLE,
  value      DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/heat_content'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 4. 海流格点（u/v 两个分量）
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_ocean_current (
  time_month STRING,
  lat        DOUBLE,
  lon        DOUBLE,
  u          DOUBLE,
  v          DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/ocean_current'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 5. 溶解氧格点
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_dissolved_oxygen (
  time_month STRING,
  lat        DOUBLE,
  lon        DOUBLE,
  value      DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/dissolved_oxygen'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 6. 渔船属性表（12 列）
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_fishing_vessels (
  mmsi                 BIGINT,
  year                 INT,
  flag_ais             STRING,
  flag_reg             STRING,
  flag_gfw             STRING,
  vessel_class         STRING,
  vessel_class_score   DOUBLE,
  self_reported_length_m DOUBLE,
  length_m             DOUBLE,
  engine_power_kw      DOUBLE,
  tonnage_gt           DOUBLE,
  tonnage_gt_registry  DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/fishing_vessels'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 7. 渔船逐日作业表（date 为保留字，用反引号）
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_fishing_daily (
  `date`       STRING,
  cell_ll_lat  DOUBLE,
  cell_ll_lon  DOUBLE,
  mmsi         BIGINT,
  hours        DOUBLE,
  fishing_hours DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/fishing_daily'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ========== 建表完成 ==========

-- ============================================
-- 质量控制：核对各表行数（与本地预处理结果一致）
-- 期望: temp 20400 / sal 20400 / heat 21600 / cur 14352 / oxy 17280
--       vessels 132945 / daily 10242938
-- ============================================
SELECT 'ods_temperature'      AS tbl, COUNT(*) AS cnt FROM ocean.ods_temperature
UNION ALL SELECT 'ods_salinity',        COUNT(*) FROM ocean.ods_salinity
UNION ALL SELECT 'ods_heat_content',    COUNT(*) FROM ocean.ods_heat_content
UNION ALL SELECT 'ods_ocean_current',   COUNT(*) FROM ocean.ods_ocean_current
UNION ALL SELECT 'ods_dissolved_oxygen',COUNT(*) FROM ocean.ods_dissolved_oxygen
UNION ALL SELECT 'ods_fishing_vessels', COUNT(*) FROM ocean.ods_fishing_vessels
UNION ALL SELECT 'ods_fishing_daily',   COUNT(*) FROM ocean.ods_fishing_daily;
