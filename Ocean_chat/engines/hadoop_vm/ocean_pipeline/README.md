# ocean_pipeline · 海洋四层数仓骨架

这是海洋数仓在虚拟机内直接执行的独立版本，不依赖 PyHive、SQLAlchemy、JDBC 或 Java 编程接口。

设计原则：

- 保持原有四层业务口径不变：ODS 映射原始数据，DWD 清洗去重，DWS 年度/剖面汇总，ADS 输出指标。
- 只参数化运行环境、年份窗口和物理质控阈值，不把四层 SQL 变成模型自由拼 SQL。
- DWD/DWS/ADS 使用稳定的建表结构 + `INSERT OVERWRITE`，修改参数后重跑会真正重算。
- ODS 只建外部表，不清理、不删除原始数据。
- 原 `engines/hadoop_vm/sql/*_ocean.sql` 保持不动，作为回滚基线。

## 文件

```text
ocean_pipeline/
├─ params.env       # 默认参数，可用环境变量覆盖
├─ ods.sql          # 11 张 ODS 外部表
├─ dwd.sql          # 9 张 DWD 清洗表
├─ dws.sql          # 8 张 DWS 汇总表
├─ ads.sql          # 6 张 ADS 指标表（默认 Hive，Spark 可选）
├─ run_pipeline.sh  # 四层执行入口
└─ README.md
```

## 前置条件

1. 虚拟机已启动 HDFS、YARN、Hive metastore。
2. 已执行 `source /etc/profile`，`hive` 在 `PATH` 中；只有 `ADS_ENGINE=spark` 时才需要 `spark-sql`。
3. HDFS 中已经存在 ODS 原始数据，默认根目录为 `/hdfs/ocean`。
4. 原始 CSV 使用逗号分隔，首行为表头；ODS 表已配置跳过表头。
5. Hive 表和 HDFS 目录的对应关系如下。

| 层 | 表 | 默认 HDFS 目录 |
|---|---|---|
| ODS | `temperature_grid` | `/hdfs/ocean/ods/temperature` |
| ODS | `salinity_grid` | `/hdfs/ocean/ods/salinity` |
| ODS | `heat_content_grid` | `/hdfs/ocean/ods/heat_content` |
| ODS | `ocean_current_grid` | `/hdfs/ocean/ods/ocean_current` |
| ODS | `dissolved_oxygen_grid` | `/hdfs/ocean/ods/dissolved_oxygen` |
| ODS | `fishing_vessels` | `/hdfs/ocean/ods/fishing_vessels` |
| ODS | `fishing_daily` | `/hdfs/ocean/ods/fishing_daily` |
| ODS | `temp_profile_lon130` | `/hdfs/ocean/ods/temp_profile_lon130` |
| ODS | `temp_profile_lat30` | `/hdfs/ocean/ods/temp_profile_lat30` |
| ODS | `salinity_profile_lon130` | `/hdfs/ocean/ods/salinity_profile_lon130` |
| ODS | `salinity_profile_lat30` | `/hdfs/ocean/ods/salinity_profile_lat30` |

## 放到虚拟机

在 Windows 侧把整个 `ocean_pipeline` 目录传到虚拟机，例如：

```powershell
scp -r "F:\deep learning__venv\Ocean_chat\engines\hadoop_vm\ocean_pipeline" root@192.168.233.131:/app/data/
```

虚拟机内：

```bash
cd /app/data/ocean_pipeline
chmod +x run_pipeline.sh
source /etc/profile
```

## 执行

```bash
# 全链路
bash run_pipeline.sh all

# 只跑某一层
bash run_pipeline.sh ods
bash run_pipeline.sh dwd
bash run_pipeline.sh dws
bash run_pipeline.sh ads
```

`ads` 默认使用 `hive`，其余层也使用 `hive`。只有显式设置 `ADS_ENGINE=spark` 时才走 `spark-sql`。

> **重要：** 当前 VM 是 Spark 2.4.8 + Hive 2.3.7。Spark 2.4.8 默认使用 Hive 1.2.1 的 metastore client，实测会把 `hive_metadata.VERSION` 写成 `1.2.0`，随后 Hive 2.3.7 会报 schema version mismatch。因此 ADS 默认用 Hive 执行。除非已经给 Spark 配好 Hive 2.3.7 的 metastore client 和 jars，否则不要设置 `ADS_ENGINE=spark`。

## 默认参数

默认值来自之前实际跑过的海洋任务：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `START_YEAR` / `END_YEAR` | `2018` / `2022` | 格点数据和渔船数据的年份窗口 |
| `TEMP_MIN` / `TEMP_MAX` | `-2` / `35` | 温度物理范围 |
| `SALINITY_MIN` / `SALINITY_MAX` | `0` / `45` | 盐度物理范围 |
| `HEAT_MIN` / `HEAT_MAX` | `-1e10` / `1e11` | 热含量物理范围 |
| `CURRENT_ABS_MAX` | `5` | 流速 u/v 绝对值上限 |
| `OXYGEN_MIN` / `OXYGEN_MAX` | `0` / `500` | 溶解氧物理范围 |
| `VESSEL_SCORE_MIN` | `0.8` | 渔船类型置信度下限 |
| `VESSEL_LENGTH_MIN` / `MAX` | `5` / `200` | 渔船长度范围（米） |
| `FLAG_TOP_N` | `20` | 船旗国排行数量 |
| `SECTION_LON` / `SECTION_LAT` | `130E` / `30N` | 剖面断面标签 |

临时覆盖示例：

```bash
START_YEAR=2020 END_YEAR=2022 bash run_pipeline.sh all
TEMP_MAX=32 FLAG_TOP_N=10 bash run_pipeline.sh all
ODS_DB=ods_test DWD_DB=dwd_test DWS_DB=dws_test ADS_DB=ads_test \
  HDFS_ROOT=/hdfs/ocean_test bash run_pipeline.sh all
```

注意：使用不同的库名或 HDFS 根目录时，目标库和目录必须已经存在，并确实包含对应数据。

## 口径说明

- `fishing_daily` 目前只做 ODS 映射，原 DWD/DWS/ADS 链路没有使用它；后续要做捕捞强度分析时，再单独补 DWD 明细和 DWS 汇总。
- `vessel_type_distribution` 和 `flag_ranking_top20` 直接读 DWD 明细，因为现有 DWS 只有年度渔船数量，没有按作业类型和船旗国的汇总。`ads.sql` 顶部已注明这一点。

## 重跑行为

- `ods.sql`：`CREATE EXTERNAL TABLE IF NOT EXISTS`，只修正元数据映射，不删除 ODS 目录。
- `dwd.sql`、`dws.sql`、`ads.sql`：先保证表结构存在，再 `INSERT OVERWRITE` 重算派生结果。
- 因此改年份或质控阈值后重跑会覆盖旧结果，不会出现“表已存在所以直接跳过”的假成功。
- 如果 DWD/DWS/ADS 表结构曾被手工改过，`INSERT OVERWRITE` 可能因列不匹配而报错；这是有意的失败，不会静默写入错误数据。

## 结果核验

每个 SQL 文件最后都会输出当前层各表行数。建议按顺序核验：

```bash
# ODS 应全部大于 0
bash run_pipeline.sh ods

# DWD 应全部大于 0
bash run_pipeline.sh dwd

# DWS 每年一行左右（剖面表按断面/深度层分组）
bash run_pipeline.sh dws

# ADS 指标表应有数据
bash run_pipeline.sh ads
```

还可以在虚拟机里抽查：

```bash
hive -e "SELECT * FROM ads_ocean.temp_annual_trend ORDER BY year LIMIT 10;"
hive -e "SELECT * FROM ads_ocean.vessel_size_trend ORDER BY year LIMIT 10;"
```

## 当前边界

这个骨架只负责四层数仓本身，不包含：

- Windows 侧上传 CSV 到 HDFS；
- 文件上传后的自动建表；
- MySQL 结果导出；
- Agent 工具调用和自然语言查询；
- 调度、告警、权限控制。

这些可以在此目录之上继续封装，但四层 SQL 的口径不要交给模型自由改写。
