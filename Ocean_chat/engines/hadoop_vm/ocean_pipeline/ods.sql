-- ============================================================
-- Ocean warehouse / ODS layer
-- 11 external tables. This layer only maps existing HDFS files.
-- It does not clean, rewrite, or delete source data.
--
-- Required variables:
--   ${hivevar:ods_db}
--   ${hivevar:hdfs_root}
-- ============================================================

CREATE DATABASE IF NOT EXISTS ${hivevar:ods_db};

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.temperature_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/temperature'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.salinity_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/salinity'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.heat_content_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/heat_content'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.ocean_current_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, u DOUBLE, v DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/ocean_current'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.dissolved_oxygen_grid (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/dissolved_oxygen'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.fishing_vessels (
  mmsi BIGINT, year INT, flag_ais STRING, flag_reg STRING, flag_gfw STRING,
  vessel_class STRING, vessel_class_score DOUBLE, self_reported_length_m DOUBLE,
  length_m DOUBLE, engine_power_kw DOUBLE, tonnage_gt DOUBLE, tonnage_gt_registry DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/fishing_vessels'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.fishing_daily (
  `date` STRING, cell_ll_lat DOUBLE, cell_ll_lon DOUBLE, mmsi BIGINT,
  hours DOUBLE, fishing_hours DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/fishing_daily'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.temp_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/temp_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.temp_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/temp_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.salinity_profile_lon130 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/salinity_profile_lon130'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE EXTERNAL TABLE IF NOT EXISTS ${hivevar:ods_db}.salinity_profile_lat30 (
  lat DOUBLE, lon DOUBLE, depth DOUBLE, value DOUBLE
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '${hivevar:hdfs_root}/ods/salinity_profile_lat30'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ODS row counts. A zero is a data/location problem, not a successful empty result.
SELECT 'temperature_grid' AS tbl, COUNT(*) AS cnt FROM ${hivevar:ods_db}.temperature_grid
UNION ALL SELECT 'salinity_grid', COUNT(*) FROM ${hivevar:ods_db}.salinity_grid
UNION ALL SELECT 'heat_content_grid', COUNT(*) FROM ${hivevar:ods_db}.heat_content_grid
UNION ALL SELECT 'ocean_current_grid', COUNT(*) FROM ${hivevar:ods_db}.ocean_current_grid
UNION ALL SELECT 'dissolved_oxygen_grid', COUNT(*) FROM ${hivevar:ods_db}.dissolved_oxygen_grid
UNION ALL SELECT 'fishing_vessels', COUNT(*) FROM ${hivevar:ods_db}.fishing_vessels
UNION ALL SELECT 'fishing_daily', COUNT(*) FROM ${hivevar:ods_db}.fishing_daily
UNION ALL SELECT 'temp_profile_lon130', COUNT(*) FROM ${hivevar:ods_db}.temp_profile_lon130
UNION ALL SELECT 'temp_profile_lat30', COUNT(*) FROM ${hivevar:ods_db}.temp_profile_lat30
UNION ALL SELECT 'salinity_profile_lon130', COUNT(*) FROM ${hivevar:ods_db}.salinity_profile_lon130
UNION ALL SELECT 'salinity_profile_lat30', COUNT(*) FROM ${hivevar:ods_db}.salinity_profile_lat30;
