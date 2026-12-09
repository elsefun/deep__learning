-- ============================================================
-- Ocean warehouse / DWD layer
-- 9 managed ORC tables, rebuilt with INSERT OVERWRITE.
--
-- Fixed business logic:
--   vessel attribute cleaning + dedup, physical range QC, section merge.
-- Tunable values:
--   year window, temperature/salinity/heat/current/oxygen ranges,
--   vessel score and length thresholds, section labels.
--
-- This file is re-runnable: table definitions are stable and each
-- INSERT OVERWRITE replaces the previous derived result.
-- ============================================================

CREATE DATABASE IF NOT EXISTS ${hivevar:dwd_db};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.fishing_vessels_clean (
  mmsi BIGINT,
  year INT,
  flag STRING,
  vessel_class STRING,
  vessel_class_score DOUBLE,
  vessel_length DOUBLE,
  engine_power DOUBLE,
  tonnage DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.fishing_vessels_clean
SELECT
  mmsi,
  year,
  COALESCE(flag_gfw, flag_ais, flag_reg, 'UNKNOWN') AS flag,
  vessel_class,
  vessel_class_score,
  COALESCE(length_m, self_reported_length_m) AS vessel_length,
  COALESCE(engine_power_kw, -1) AS engine_power,
  COALESCE(tonnage_gt, tonnage_gt_registry) AS tonnage
FROM ${hivevar:ods_db}.fishing_vessels
WHERE vessel_class_score >= ${hivevar:vessel_score_min}
  AND vessel_class IS NOT NULL
  AND (length_m IS NULL OR (length_m >= ${hivevar:vessel_length_min} AND length_m <= ${hivevar:vessel_length_max}))
  AND year BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.fishing_vessels_dedup (
  mmsi BIGINT,
  year INT,
  flag STRING,
  vessel_class STRING,
  vessel_class_score DOUBLE,
  vessel_length DOUBLE,
  engine_power DOUBLE,
  tonnage DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.fishing_vessels_dedup
SELECT mmsi, year, flag, vessel_class, vessel_class_score,
       vessel_length, engine_power, tonnage
FROM (
  SELECT *,
    ROW_NUMBER() OVER (PARTITION BY mmsi, year ORDER BY vessel_class_score DESC) AS rn
  FROM ${hivevar:dwd_db}.fishing_vessels_clean
) t
WHERE rn = 1;

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.temperature_clean (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.temperature_clean
SELECT time_month, lat, lon, value
FROM ${hivevar:ods_db}.temperature_grid
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:temp_min} AND ${hivevar:temp_max}
  AND CAST(SUBSTR(time_month, 1, 4) AS INT) BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.salinity_clean (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.salinity_clean
SELECT time_month, lat, lon, value
FROM ${hivevar:ods_db}.salinity_grid
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:salinity_min} AND ${hivevar:salinity_max}
  AND CAST(SUBSTR(time_month, 1, 4) AS INT) BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.heat_content_clean (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.heat_content_clean
SELECT time_month, lat, lon, value
FROM ${hivevar:ods_db}.heat_content_grid
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:heat_min} AND ${hivevar:heat_max}
  AND CAST(SUBSTR(time_month, 1, 4) AS INT) BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.ocean_current_clean (
  time_month STRING, lat DOUBLE, lon DOUBLE, u DOUBLE, v DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.ocean_current_clean
SELECT time_month, lat, lon, u, v
FROM ${hivevar:ods_db}.ocean_current_grid
WHERE (u IS NOT NULL OR v IS NOT NULL)
  AND (u IS NULL OR (u >= -${hivevar:current_abs_max} AND u <= ${hivevar:current_abs_max}))
  AND (v IS NULL OR (v >= -${hivevar:current_abs_max} AND v <= ${hivevar:current_abs_max}))
  AND CAST(SUBSTR(time_month, 1, 4) AS INT) BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.dissolved_oxygen_clean (
  time_month STRING, lat DOUBLE, lon DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.dissolved_oxygen_clean
SELECT time_month, lat, lon, value
FROM ${hivevar:ods_db}.dissolved_oxygen_grid
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:oxygen_min} AND ${hivevar:oxygen_max}
  AND CAST(SUBSTR(time_month, 1, 4) AS INT) BETWEEN ${hivevar:start_year} AND ${hivevar:end_year};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.temp_profile_clean (
  section STRING, coord DOUBLE, depth DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.temp_profile_clean
SELECT '${hivevar:section_lon}' AS section, lat AS coord, depth, value
FROM ${hivevar:ods_db}.temp_profile_lon130
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:temp_min} AND ${hivevar:temp_max}
UNION ALL
SELECT '${hivevar:section_lat}' AS section, lon AS coord, depth, value
FROM ${hivevar:ods_db}.temp_profile_lat30
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:temp_min} AND ${hivevar:temp_max};

CREATE TABLE IF NOT EXISTS ${hivevar:dwd_db}.salinity_profile_clean (
  section STRING, coord DOUBLE, depth DOUBLE, value DOUBLE
) STORED AS ORC;

INSERT OVERWRITE TABLE ${hivevar:dwd_db}.salinity_profile_clean
SELECT '${hivevar:section_lon}' AS section, lat AS coord, depth, value
FROM ${hivevar:ods_db}.salinity_profile_lon130
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:salinity_min} AND ${hivevar:salinity_max}
UNION ALL
SELECT '${hivevar:section_lat}' AS section, lon AS coord, depth, value
FROM ${hivevar:ods_db}.salinity_profile_lat30
WHERE value IS NOT NULL
  AND value BETWEEN ${hivevar:salinity_min} AND ${hivevar:salinity_max};

-- DWD row counts. Zero values must be investigated before running DWS/ADS.
SELECT 'fishing_vessels_clean' AS tbl, COUNT(*) AS cnt FROM ${hivevar:dwd_db}.fishing_vessels_clean
UNION ALL SELECT 'fishing_vessels_dedup', COUNT(*) FROM ${hivevar:dwd_db}.fishing_vessels_dedup
UNION ALL SELECT 'temperature_clean', COUNT(*) FROM ${hivevar:dwd_db}.temperature_clean
UNION ALL SELECT 'salinity_clean', COUNT(*) FROM ${hivevar:dwd_db}.salinity_clean
UNION ALL SELECT 'heat_content_clean', COUNT(*) FROM ${hivevar:dwd_db}.heat_content_clean
UNION ALL SELECT 'ocean_current_clean', COUNT(*) FROM ${hivevar:dwd_db}.ocean_current_clean
UNION ALL SELECT 'dissolved_oxygen_clean', COUNT(*) FROM ${hivevar:dwd_db}.dissolved_oxygen_clean
UNION ALL SELECT 'temp_profile_clean', COUNT(*) FROM ${hivevar:dwd_db}.temp_profile_clean
UNION ALL SELECT 'salinity_profile_clean', COUNT(*) FROM ${hivevar:dwd_db}.salinity_profile_clean;
