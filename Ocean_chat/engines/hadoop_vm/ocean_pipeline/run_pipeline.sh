#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/params.env"

require_bin() {
  local bin="$1"
  local layer="$2"
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "ERROR: executable not found for ${layer}: $bin" >&2
    echo "Run 'source /etc/profile' first, or set the corresponding *_BIN variable." >&2
    exit 127
  fi
}

COMMON=(
  --hivevar "ods_db=$ODS_DB"
  --hivevar "dwd_db=$DWD_DB"
  --hivevar "dws_db=$DWS_DB"
  --hivevar "ads_db=$ADS_DB"
  --hivevar "hdfs_root=$HDFS_ROOT"
  --hivevar "start_year=$START_YEAR"
  --hivevar "end_year=$END_YEAR"
  --hivevar "temp_min=$TEMP_MIN"
  --hivevar "temp_max=$TEMP_MAX"
  --hivevar "salinity_min=$SALINITY_MIN"
  --hivevar "salinity_max=$SALINITY_MAX"
  --hivevar "heat_min=$HEAT_MIN"
  --hivevar "heat_max=$HEAT_MAX"
  --hivevar "current_abs_max=$CURRENT_ABS_MAX"
  --hivevar "oxygen_min=$OXYGEN_MIN"
  --hivevar "oxygen_max=$OXYGEN_MAX"
  --hivevar "vessel_score_min=$VESSEL_SCORE_MIN"
  --hivevar "vessel_length_min=$VESSEL_LENGTH_MIN"
  --hivevar "vessel_length_max=$VESSEL_LENGTH_MAX"
  --hivevar "flag_top_n=$FLAG_TOP_N"
  --hivevar "section_lon=$SECTION_LON"
  --hivevar "section_lat=$SECTION_LAT"
)

run_layer() {
  local layer="$1"
  local sql="$SCRIPT_DIR/${layer}.sql"

  if [[ ! -f "$sql" ]]; then
    echo "ERROR: SQL file not found: $sql" >&2
    exit 2
  fi

  echo "[$(date '+%F %T')] start ${layer}"
  if [[ "$layer" == "ads" && "$ADS_ENGINE" == "spark" ]]; then
    echo "WARNING: ADS_ENGINE=spark; Spark 2.4.8 may downgrade hive_metadata.VERSION to 1.2.0." >&2
    require_bin "$SPARK_SQL_BIN" "$layer"
    "$SPARK_SQL_BIN" \
      --master "$SPARK_MASTER" \
      --driver-memory "$SPARK_DRIVER_MEMORY" \
      "${COMMON[@]}" \
      -f "$sql"
  else
    require_bin "$HIVE_BIN" "$layer"
    "$HIVE_BIN" "${COMMON[@]}" -f "$sql"
  fi
  echo "[$(date '+%F %T')] done ${layer}"
}

echo "ODS_DB=$ODS_DB DWD_DB=$DWD_DB DWS_DB=$DWS_DB ADS_DB=$ADS_DB"
echo "HDFS_ROOT=$HDFS_ROOT YEARS=$START_YEAR-$END_YEAR"
echo "SECTION_LON=$SECTION_LON SECTION_LAT=$SECTION_LAT"
echo "ADS_ENGINE=$ADS_ENGINE"

case "${1:-all}" in
  ods|dwd|dws|ads)
    run_layer "$1"
    ;;
  all)
    for layer in ods dwd dws ads; do
      run_layer "$layer"
    done
    ;;
  *)
    echo "Usage: $0 [ods|dwd|dws|ads|all]" >&2
    exit 2
    ;;
esac
