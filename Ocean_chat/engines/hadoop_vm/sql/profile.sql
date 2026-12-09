-- profile.sql 剖面数据四层建模（对齐老师06分册 ⑧⑨ + ⑦⑧）
-- ODS 4 剖面外部表 -> DWD 2 清洗表(ORC) -> DWS 2 分层聚合表(ORC)

-- ========== ODS 剖面 4 表 ==========
CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_temp_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temp_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_temp_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/temp_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_salinity_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ocean.ods_salinity_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/hdfs/ocean/ods/salinity_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ========== DWD 剖面清洗表（合并两断面 section+coord+depth+value） ==========
CREATE TABLE IF NOT EXISTS ocean.dwd_temp_profile_clean
STORED AS ORC
AS
SELECT '130E' AS section, lat AS coord, depth, value
FROM ocean.ods_temp_profile_lon130
WHERE value IS NOT NULL AND value BETWEEN -2 AND 35
UNION ALL
SELECT '30N' AS section, lon AS coord, depth, value
FROM ocean.ods_temp_profile_lat30
WHERE value IS NOT NULL AND value BETWEEN -2 AND 35;

CREATE TABLE IF NOT EXISTS ocean.dwd_salinity_profile_clean
STORED AS ORC
AS
SELECT '130E' AS section, lat AS coord, depth, value
FROM ocean.ods_salinity_profile_lon130
WHERE value IS NOT NULL AND value BETWEEN 0 AND 45
UNION ALL
SELECT '30N' AS section, lon AS coord, depth, value
FROM ocean.ods_salinity_profile_lat30
WHERE value IS NOT NULL AND value BETWEEN 0 AND 45;

-- ========== DWS 剖面分层聚合表（断面 x 4深度层） ==========
CREATE TABLE IF NOT EXISTS ocean.dws_temp_profile_layer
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
FROM ocean.dwd_temp_profile_clean
WHERE value IS NOT NULL
GROUP BY section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END;

CREATE TABLE IF NOT EXISTS ocean.dws_salinity_profile_layer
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
FROM ocean.dwd_salinity_profile_clean
WHERE value IS NOT NULL
GROUP BY section,
  CASE
    WHEN depth <= 100 THEN '表层(0-100m)'
    WHEN depth <= 500 THEN '中层(100-500m)'
    WHEN depth <= 1000 THEN '深层(500-1000m)'
    ELSE '深海(>1000m)'
  END;

-- ========== 质控：8 表行数 ==========
SELECT 'ods_temp_lon130' AS tbl, COUNT(*) AS cnt FROM ocean.ods_temp_profile_lon130
UNION ALL SELECT 'ods_temp_lat30', COUNT(*) FROM ocean.ods_temp_profile_lat30
UNION ALL SELECT 'ods_sal_lon130', COUNT(*) FROM ocean.ods_salinity_profile_lon130
UNION ALL SELECT 'ods_sal_lat30', COUNT(*) FROM ocean.ods_salinity_profile_lat30
UNION ALL SELECT 'dwd_temp_clean', COUNT(*) FROM ocean.dwd_temp_profile_clean
UNION ALL SELECT 'dwd_sal_clean', COUNT(*) FROM ocean.dwd_salinity_profile_clean
UNION ALL SELECT 'dws_temp_layer', COUNT(*) FROM ocean.dws_temp_profile_layer
UNION ALL SELECT 'dws_sal_layer', COUNT(*) FROM ocean.dws_salinity_profile_layer;
