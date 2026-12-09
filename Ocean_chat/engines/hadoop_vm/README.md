# hadoop_vm · Hadoop 虚拟机运维脚本集

从 `F:\海洋大数据\scripts\vm_*.py` 迁移而来（2026-11-30），共 **46 个脚本 + 12 个 SQL + 4 个配置模板**。
用途：从 Windows 侧通过 SSH 驱动 `192.168.233.131` 上的 Hadoop/Hive/Spark 四层数仓。

## 目录结构

```
engines/hadoop_vm/
├─ config.py              # 连接配置（环境变量可覆盖）
├─ vm_ssh.py              # 通用执行入口：run(cmd) -> (code, out, err)
├─ vm_*.py                # 46 个运维脚本
├─ sql/                   # ODS/DWD/DWS/ADS 建表与清洗 SQL（含 ocean 版）
├─ standalone/            # 单节点模式配置模板（core-site / hdfs-site / yarn-site / spark-defaults）
└─ export_to_mysql.py     # ADS -> MySQL 导出脚本（由 vm_export_mysql.py 上传到 VM 执行）
```

## 前置条件

1. VMware 里的 hadoop 虚拟机已开机，Windows 能连通 `192.168.233.131:22`。
2. 本机 Python 环境已安装 `paramiko`（当前 venv 已装）。
3. 数据目录仍保持在 `F:\海洋大数据`，或用环境变量 `OCEAN_DATA_ROOT` 指向新位置。

## 快速开始

```powershell
# 1) 连通性
python engines/hadoop_vm/vm_ssh.py "hostname; jps"

# 2) 看四层库是否还在
python engines/hadoop_vm/vm_list_tables.py

# 3) 逐层执行（ods -> dwd -> dws -> ads）
python engines/hadoop_vm/vm_build_four_layers.py ods
python engines/hadoop_vm/vm_build_four_layers.py dwd
python engines/hadoop_vm/vm_build_four_layers.py dws
python engines/hadoop_vm/vm_build_four_layers.py ads

# 4) 导出到 MySQL
python engines/hadoop_vm/vm_export_mysql.py
```

## 配置

连接信息集中在 `config.py`，默认沿用原脚本的 `<自行设置 OCEAN_VM_* 环境变量>`，可用环境变量覆盖：

| 变量 | 含义 | 默认 |
|---|---|---|
| `OCEAN_VM_HOST` | 虚拟机地址 | 192.168.233.131 |
| `OCEAN_VM_PORT` | SSH 端口 | 22 |
| `OCEAN_VM_USER` | 用户名 | root |
| `OCEAN_VM_PASSWORD` | 口令 | **（必填，无默认值）** |
| `OCEAN_DATA_ROOT` | 本机数据根目录 | F:\海洋大数据 |

> 除 `vm_ssh.py` 外，其余脚本仍保留各自文件内的连接常量（迁移时未改动，保证行为与原脚本一致）。
> 后续接 HTTP 工具层时，统一改为从 `config.py` 读取。

## 脚本索引

### A. 连接与启动（4）

| 脚本 | 用途 |
|---|---|
| `vm_ssh.py` | 远程执行单条命令，其他脚本的基础入口 |
| `vm_start_hadoop.py` | 启动 HDFS + YARN（跳过不可达节点） |
| `vm_check_svc.py` | 检查 MySQL / Hadoop / Hive metastore 服务状态 |
| `vm_test_spark.py` | 测试 spark-sql 能否连上 Hive metastore |

### B. 四层构建（8）

| 脚本 | 用途 |
|---|---|
| `vm_build_four_layers.py` | 上传并执行 `sql/{stage}_ocean.sql`，打印质控结果 |
| `vm_run_dwd.py` | 上传并后台执行 `sql/dwd.sql` |
| `vm_run_dws.py` | 上传并后台执行 `sql/dws.sql` |
| `vm_run_ads.py` | 重算 ADS 层指标表 |
| `vm_run_profile.py` | 上传并执行 `sql/profile.sql`（剖面四层） |
| `vm_dws_profile_extra.py` | 补建 DWS 剖面分层 2 张表 |
| `vm_profile_upload.py` | 上传 4 个剖面 CSV 到 VM 并放入 HDFS |
| `vm_count_all.py` | 全量核验四层 34 张表行数（写报告用） |

### C. 校验与核查（12）

| 脚本 | 用途 |
|---|---|
| `vm_list_tables.py` / `vm_list_tables2.py` | 列出所有库表及行数 |
| `vm_verify_ads.py` / `vm_verify_ads2.py` | 查询 ADS 各表验证内容 |
| `vm_verify_hive.py` | 验证单节点模式下各层表可查 |
| `vm_verify_mysql.py` | 验证 MySQL `ocean_results` 中的数据 |
| `vm_check_layers.py` | 验证 `dws_ocean` / `ads_ocean` 现状 |
| `vm_check_yearly.py` | 查 yearly 表年份分布，定位缺年 |
| `vm_check_ads.py` | 检查 `ads_run.log` 真实执行状态 |
| `vm_check_profile.py` | 轮询 `profile.sql` 执行进度 |
| `vm_dump_ddl.py` | 导出各表 `SHOW CREATE TABLE` 到 `sql/ocean_create_tables.txt` |
| `vm_hive_inspect.py` | 查 metastore 里是否存在目标表并备份配置 |

### D. 环境诊断（12）

| 脚本 | 用途 |
|---|---|
| `vm_check_env2.py` | 环境 + 库表总体探查 |
| `vm_check_mysql.py` | MySQL / HDFS / PySpark 状态 |
| `vm_check_mysql_conn.py` | hive-site 账号密码 + hosts |
| `vm_check_python.py` | 查找 VM 上的 Python 与 pyspark |
| `vm_check_spark.py` | Spark-Hive 集成状态 |
| `vm_check_meta.py` / `vm_check_metadb.py` | metastore 关键状态 / 元数据库 schema 版本 |
| `vm_check_hive_cfg.py` / `vm_check_hive_err.py` / `vm_check_hive_pwd.py` | hive-site 配置、报错堆栈、账号密码 |
| `vm_check_schema_cfg.py` | schema 校验配置 + 建库测试 |
| `vm_diag.py` | metastore 状态诊断 |

### E. 环境修复（9）

| 脚本 | 用途 |
|---|---|
| `vm_fix_metastore.py` | 修复 VERSION=2.3.0 并重启 metastore |
| `vm_fix_schema.py` | 修正 `hive_metadata.VERSION`（先备份） |
| `vm_fix_version.py` | 修复 schema 版本 + ADS 库位置指向 HDFS |
| `vm_fix_vmem.py` | 关闭 NodeManager 虚拟内存检查并重启 YARN |
| `vm_config_spark_hive.py` | 配置 Spark 连接 Hive metastore |
| `vm_switch_standalone.py` | 从 HA 集群切换为单节点模式（使用 `standalone/`） |
| `vm_hive_cfg.py` / `vm_hive_ver.py` | 查看 Hive 配置 / 元数据库版本 |
| `vm_parse_cfg.py` | 在 VM 上解析各组件 XML 配置（需上传到 VM 执行） |

### F. 数据导出（1）

| 脚本 | 用途 |
|---|---|
| `vm_export_mysql.py` | 建库 + 上传 `export_to_mysql.py` + spark-submit 导出 + 轮询日志 |

## 注意事项

- 这些脚本是**一次性运维脚本**，大量是当时排障留下的，不要无脑全部执行；先看清用途。
- 脚本用明文口令连接 SSH，仅限内网实验环境；接入 Agent 工具层时应改为密钥 + 只读白名单。
- `vm_parse_cfg.py` 需要在 VM 内部运行（读 `/app/...` 本地路径），不是从 Windows 侧跑。
- SQL 里的库名是 `ods_ocean / dwd_ocean / dws_ocean / ads_ocean`；`sql/` 下另有电商版的 `ods.sql / dwd.sql / dws.sql / ads.sql`，不要混淆。