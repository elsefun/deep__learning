-- ============================================================
-- Ocean warehouse / DWS layer
-- 8 managed ORC tables, rebuilt with INSERT OVERWRITE.
--
-- Fixed business logic:
--   annual aggregation and fixed depth-layer boundaries.
-- Tunable values:
--   database names only. Year filtering and QC already happened in DWD.
-- ============================================================

CREATE DATABASE IF NOT EXISTS ${hivevar:dws_db};

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.temp_yearly (
  year INT, avg_temp DOUBLE, min_temp DOUBLE, max_temp DOUBLE, grid_count BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.temp_yearly
SELECT year,
       ROUND(AVG(value), 4) AS avg_temp,
       ROUND(MIN(value), 4) AS min_temp,
       ROUND(MAX(value), 4) AS max_temp,
       COUNT(*) AS grid_count
FROM (
  SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year, value
  FROM ${hivevar:dwd_db}.temperature_clean
  WHERE value IS NOT NULL
) t
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.salinity_yearly (
  year INT, avg_salinity DOUBLE, min_salinity DOUBLE, max_salinity DOUBLE, grid_count BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.salinity_yearly
SELECT year,
       ROUND(AVG(value), 4) AS avg_salinity,
       ROUND(MIN(value), 4) AS min_salinity,
       ROUND(MAX(value), 4) AS max_salinity,
       COUNT(*) AS grid_count
FROM (
  SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year, value
  FROM ${hivevar:dwd_db}.salinity_clean
  WHERE value IS NOT NULL
) t
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.heat_content_yearly (
  year INT, avg_heat_content DOUBLE, min_heat_content DOUBLE, max_heat_content DOUBLE, grid_count BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.heat_content_yearly
SELECT year,
       ROUND(AVG(value), 4) AS avg_heat_content,
       ROUND(MIN(value), 4) AS min_heat_content,
       ROUND(MAX(value), 4) AS max_heat_content,
       COUNT(*) AS grid_count
FROM (
  SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year, value
  FROM ${hivevar:dwd_db}.heat_content_clean
  WHERE value IS NOT NULL
) t
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.ocean_current_yearly (
  year INT, avg_u DOUBLE, avg_v DOUBLE, grid_count BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.ocean_current_yearly
SELECT year,
       ROUND(AVG(u), 4) AS avg_u,
       ROUND(AVG(v), 4) AS avg_v,
       COUNT(*) AS grid_count
FROM (
  SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year, u, v
  FROM ${hivevar:dwd_db}.ocean_current_clean
) t
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.dissolved_oxygen_yearly (
  year INT, avg_oxygen DOUBLE, min_oxygen DOUBLE, max_oxygen DOUBLE, grid_count BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.dissolved_oxygen_yearly
SELECT year,
       ROUND(AVG(value), 4) AS avg_oxygen,
       ROUND(MIN(value), 4) AS min_oxygen,
       ROUND(MAX(value), 4) AS max_oxygen,
       COUNT(*) AS grid_count
FROM (
  SELECT CAST(SUBSTR(time_month, 1, 4) AS INT) AS year, value
  FROM ${hivevar:dwd_db}.dissolved_oxygen_clean
  WHERE value IS NOT NULL
) t
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.vessel_yearly (
  year INT, vessel_count BIGINT, avg_length DOUBLE, avg_power DOUBLE, avg_tonnage DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.vessel_yearly
SELECT year,
       COUNT(DISTINCT mmsi) AS vessel_count,
       ROUND(AVG(vessel_length), 2) AS avg_length,
       ROUND(AVG(engine_power), 2) AS avg_power,
       ROUND(AVG(tonnage), 2) AS avg_tonnage
FROM ${hivevar:dwd_db}.fishing_vessels_dedup
GROUP BY year;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.temp_profile_layer (
  section STRING, layer STRING, avg_temp DOUBLE, min_temp DOUBLE, max_temp DOUBLE, cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.temp_profile_layer
SELECT section, layer,
       ROUND(AVG(value), 4) AS avg_temp,
       ROUND(MIN(value), 4) AS min_temp,
       ROUND(MAX(value), 4) AS max_temp,
       COUNT(*) AS cnt
FROM (
  SELECT section, value,
    CASE
      WHEN depth <= 100 THEN '表层(0-100m)'
      WHEN depth <= 500 THEN '中层(100-500m)'
      WHEN depth <= 1000 THEN '深层(500-1000m)'
      ELSE '深海(>1000m)'
    END AS layer
  FROM ${hivevar:dwd_db}.temp_profile_clean
  WHERE value IS NOT NULL
) t
GROUP BY section, layer;

CREATE TABLE IF NOT EXISTS ${hivevar:dws_db}.salinity_profile_layer (
  section STRING, layer STRING, avg_salinity DOUBLE, min_salinity DOUBLE, max_salinity DOUBLE, cnt BIGINT
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dws_db}.salinity_profile_layer
SELECT section, layer,
       ROUND(AVG(value), 4) AS avg_salinity,
       ROUND(MIN(value), 4) AS min_salinity,
       ROUND(MAX(value), 4) AS max_salinity,
       COUNT(*) AS cnt
FROM (
  SELECT section, value,
    CASE
      WHEN depth <= 100 THEN '表层(0-100m)'
      WHEN depth <= 500 THEN '中层(100-500m)'
      WHEN depth <= 1000 THEN '深层(500-1000m)'
      ELSE '深海(>1000m)'
    END AS layer
  FROM ${hivevar:dwd_db}.salinity_profile_clean
  WHERE value IS NOT NULL
) t
GROUP BY section, layer;

-- DWS row counts.
SELECT 'temp_yearly' AS tbl, COUNT(*) AS cnt FROM ${hivevar:dws_db}.temp_yearly
UNION ALL SELECT 'salinity_yearly', COUNT(*) FROM ${hivevar:dws_db}.salinity_yearly
UNION ALL SELECT 'heat_content_yearly', COUNT(*) FROM ${hivevar:dws_db}.heat_content_yearly
UNION ALL SELECT 'ocean_current_yearly', COUNT(*) FROM ${hivevar:dws_db}.ocean_current_yearly
UNION ALL SELECT 'dissolved_oxygen_yearly', COUNT(*) FROM ${hivevar:dws_db}.dissolved_oxygen_yearly
UNION ALL SELECT 'vessel_yearly', COUNT(*) FROM ${hivevar:dws_db}.vessel_yearly
UNION ALL SELECT 'temp_profile_layer', COUNT(*) FROM ${hivevar:dws_db}.temp_profile_layer
UNION ALL SELECT 'salinity_profile_layer', COUNT(*) FROM ${hivevar:dws_db}.salinity_profile_layer;
