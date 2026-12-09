# pipeline_engine · 通用四层数据管道骨架

这是与 `ocean_pipeline` 并行的新引擎。`ocean_pipeline` 继续作为海洋业务的可回滚基线，不被覆盖。
新引擎解决的是另一个问题：**任意一份表格数据都可以注册成独立 dataset，按需生成自己的 ODS→DWD→DWS→ADS 链路，而不是围着磁盘上固定的 11 张海洋表写死。**

## 设计边界

- `manifest.tsv` 是数据集的节点注册表；没有引入 PyYAML 依赖。
- 每个 dataset 有独立的 `dataset_id`、表前缀、HDFS 目录和 4 个 SQL 节点。
- 节点 SQL 由 `prepare_dataset.py` 按列数和列名生成；模型不能自由拼 SQL。
- ODS 只建外部表映射标准 CSV，不修改、不删除源数据。
- DWD 做一次扫描，转成长表：`row_id / column_name / raw_value / numeric_value / date_value / is_blank / cast_failed`。
- 数值列会先去掉千分位逗号再转 DOUBLE；`YYYY` / `YYYY-MM` 日期在 `date_value` 中按 1 月 1 日 / 当月 1 日归一化用于 min/max，`raw_value` 始终保留原值。
- DWS 输出逐列画像：行数、空值、去重值、数值 min/max/avg、日期 min/max、类型转换失败数。
- ADS 输出数据集摘要、列质量排名、每列 Top N 值，可直接作为前端图表数据源。
- 执行器按依赖闭包排序；单节点失败立即停止；默认每个节点执行后查 `COUNT(*)`，0 行视为失败。
- `--dry-run` 可以只校验 SQL、变量和依赖，不启动 Hive。

## 目录

```text
pipeline_engine/
├─ params.env                  # 数据库、Hive 可执行文件、日志、校验开关
├─ manifest.tsv                # dataset → node → layer → requires → sql
├─ run_pipeline.sh             # VM 本地入口（VM 需要 Python 3）
├─ run_pipeline_remote.ps1     # Windows 入口：SSH 远程调用 VM Hive
├─ SMOKE_TEST_20261201.md      # 真实 VM 冒烟测试报告
├─ toolbox/
│  ├─ pipeline_lib.py          # manifest/spec/依赖/变量校验
│  ├─ prepare_dataset.py       # 上传卡片 → 数据集 spec + 四层 SQL
│  ├─ hdfs_stage.py            # SFTP → hdfs dfs -put → 字节数校验
│  ├─ register_dataset.py      # 上传成功后再注册 dataset 的生产入口
│  └─ pipeline_runner.py       # 依赖闭包、Hive 调用、行数校验
├─ datasets/
│  └─ <dataset_id>/
│     ├─ dataset.json
│     ├─ ods.sql
│     ├─ dwd_normalize.sql
│     ├─ dws_profile.sql
│     └─ ads_summary.sql
└─ README.md
```

## 表命名

一个 `dataset_id=sales_2026` 会生成：

| 层 | 表名 |
|---|---|
| ODS | `ods_lake.ds_sales_2026_ods` |
| DWD | `dwd_lake.ds_sales_2026_dwd_long` |
| DWS | `dws_lake.ds_sales_2026_dws_profile` |
| ADS 摘要 | `ads_lake.ds_sales_2026_ads_summary` |
| ADS 列质量 | `ads_lake.ds_sales_2026_ads_column_quality` |
| ADS Top 值 | `ads_lake.ds_sales_2026_ads_top_values` |

库名可以在 `params.env` 覆盖。表名由 `table_prefix` 派生，不在 manifest 手写。

## 从上传文件注册数据集

前置：`file_reader.store_upload()` 已经把原始文件解析成 `card.json`，并在本地生成标准 UTF-8 CSV。**不需要手工 WinSCP，也不需要手工执行 `hdfs dfs -put`。**

生产入口是 `register_dataset.py`。它按以下顺序执行：

1. 校验卡片、标准 CSV、dataset_id 和 HDFS 路径；
2. SFTP 上传到 VM 临时目录；
3. 执行 `hdfs dfs -mkdir`、`hdfs dfs -put -f`；
4. 用 `hdfs dfs -test -e` 和 `hdfs dfs -stat %b` 校验文件存在且字节数与本地一致；
5. **只有上传校验通过后才生成 SQL 和 manifest**；
6. 上传失败时不写 manifest，不会留下“已注册但 HDFS 没文件”的假数据集。

```powershell
$env:VM_HOST = "192.168.233.131"
$env:VM_USER = "root"
$env:VM_PASSWORD = "<你的VM口令>"
$env:REMOTE_HDFS_BIN = "/app/hadoop/bin/hdfs"
$env:REMOTE_UPLOAD_DIR = "/tmp/pipeline_engine_upload"

F:\deep learning__venv\venv\Scripts\python.exe `
  toolbox\register_dataset.py `
  --card "路径\card.json" `
  --dataset-id sales_2026 `
  --name "2026 销售数据" `
  --hdfs-root /hdfs/ocean/datasets
```

`--dataset-id` 只允许小写字母开头、`a-z0-9_`，最长 32 字符。数据集已存在时必须显式加 `--force`。

只想检查路径、不实际传文件时使用：

```powershell
F:\deep learning__venv\venv\Scripts\python.exe `
  toolbox\register_dataset.py --card "路径\card.json" --dataset-id sales_2026 --dry-run
```

低层入口 `prepare_dataset.py` 仍然保留，但它只负责生成 SQL/spec，**不负责上传 HDFS**；只有当你已经手工确认 HDFS 文件存在时才直接调用它。

当前明确拒绝多工作表文件：**不会静默只取第一张 sheet**。多 sheet 后续应分别注册成独立 dataset，或在 prepare 层扩成多 source 数据集。

## 执行

### 方式 A：Windows → VM（当前 VM 没有 Python 3，推荐）

runner 在 Windows 上运行，SQL 通过 SFTP 自动上传到 VM 的 `/tmp/pipeline_engine_remote/`，再远程调用 Hive。虚拟机只需要 HDFS、YARN、Hive。

```powershell
$env:VM_HOST = "192.168.233.131"
$env:VM_USER = "root"
$env:VM_PASSWORD = "<你的VM口令>"
$env:PIPELINE_EXECUTOR = "ssh"
$env:REMOTE_HIVE_BIN = "/app/hive/bin/hive"

.\run_pipeline_remote.cmd --validate
.\run_pipeline_remote.cmd --dataset sales_2026 --dry-run
.\run_pipeline_remote.cmd --dataset sales_2026

# 如果系统允许 PowerShell 脚本，也可以直接运行：
# .\run_pipeline_remote.ps1 --validate
```

也可以直接调 Python：

```powershell
F:\deep learning__venv\venv\Scripts\python.exe toolbox\pipeline_runner.py `
  --root . --dataset sales_2026 --executor ssh
```

### 方式 B：在 VM 本地执行（VM 必须装有 Python 3.6+）

```bash
cd /app/data/pipeline_engine
source /etc/profile

bash run_pipeline.sh --list
bash run_pipeline.sh --validate
bash run_pipeline.sh --dataset sales_2026 --dry-run
bash run_pipeline.sh --dataset sales_2026
bash run_pipeline.sh --dataset all
```

`--dry-run` 输出的是依赖闭包和节点顺序，不会执行 Hive。调试单节点：

```bash
bash run_pipeline.sh --dataset sales_2026 --node dws.profile
```

即使只指定 `dws.profile`，执行器也会把这个节点的依赖 `dwd.normalize → ods.raw` 一并纳入闭包。

## 校验语义

`params.env` 默认：

```text
PIPELINE_VERIFY_ROWS=1
PIPELINE_MIN_ROWS=1
```

所以每个节点成功退出后还会执行：

```sql
SELECT COUNT(*) FROM <该层目标表>;
```

- 0 行默认直接失败，不把空表当成功。
- 只有显式 `--allow-empty` 才允许 0 行。
- Hive 退出码非 0 时立即停止，并打印日志路径和最后 20 行。
- ADS 节点以 `ads_summary` 的行数做门禁；列质量和 Top 值表也会在同一条 SQL 中生成。

日志默认由 `LOG_DIR` 决定；Windows SSH 模式建议指向本地目录，VM 本地模式默认 `/app/data/pipeline_engine/logs/<dataset_id>/`。

## 真实测试结果

2026-12-01 已在 VM 上用 6 行 × 5 列数据真实跑通四层：ODS 6 行、DWD 30 行、DWS 5 行、ADS 摘要 1 行；千分位金额、`YYYY-MM`、日期时间和空值均验证通过，类型转换失败为 0。另用 `register_dataset.py` 真实上传了 248 字节 CSV 到 HDFS，并完成同一套四层复跑。详见 `SMOKE_TEST_20261201.md`。

## 重跑行为

生成的 SQL 使用：

- ODS：`DROP TABLE IF EXISTS` 后重建外部表，只改元数据，不清理 HDFS 源数据。
- DWD/DWS/ADS：`DROP TABLE IF EXISTS` 后重建派生表，再 `INSERT OVERWRITE`。

因此同一 dataset 重跑会真正重算；如果 SQL 中途失败，执行器会停在失败节点，不会继续假装后面成功。

## 当前未完成

这个骨架已经覆盖“任意单表 CSV 的自动上传、注册、通用标准化与画像”，但还不是完整的自动数据中台：

- 多工作表/多文件合并尚未实现，目前显式拒绝。
- DWD 是通用长表；业务专用指标（例如温度年趋势、GMV Top10）仍需后续增加白名单节点。
- 还没有自动生成图表或导出 MySQL；ADS 表已经为图表准备好结构化结果。
- 已完成一次 6 行 × 5 列的真实上传 + Hive 冒烟测试；更大数据量、失败恢复和多工作表合并仍需继续验证。

## 与老管道的关系

- `../ocean_pipeline/`：保留不动，继续跑已验证的海洋业务口径。
- `./pipeline_engine/`：新通用骨架，负责任意上传数据集的隔离与标准化。
- 两者共用同一个 Hive/HDFS 环境，但数据库、表、HDFS 目录和 manifest 独立。
