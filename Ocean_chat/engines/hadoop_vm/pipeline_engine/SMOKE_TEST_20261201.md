# 通用四层管道 · VM 真实冒烟测试

**日期**：2026-12-01  
**Hive**：2.3.7  
**执行方式**：Windows 侧 Python 3.12 + SSH 远程 Hive（虚拟机系统 Python 只有 2.7，不能直接运行 runner）  
**dataset_id**：`smoke_sales_151611`  
**HDFS**：`/hdfs/ocean/datasets/smoke_sales_151611/ods/data.csv`  
**执行耗时**：约 538 秒

## 测试数据

6 行 × 5 列销售数据，专门覆盖：

- 带前导 0 的订单号；
- `2024-01-01`、`2024-03`、`2024-02-03 10:00:00` 三种日期写法；
- 带千分位逗号的金额：`1,200.50`、`2,300.00`、`3,450.75`；
- city 和 amount 各一个空值。

## 实际结果

| 检查项 | 结果 |
|---|---:|
| ODS 行数 | 6 |
| DWD 长表行数 | 30（6 行 × 5 列） |
| DWS 列画像行数 | 5 |
| ADS 摘要行数 | 1 |
| 总单元格 | 30 |
| 非空单元格 | 28 |
| 整体空值率 | 0.066667（2 / 30） |
| 类型转换失败 | 0 |
| amount 最小值 | 450.25 |
| amount 最大值 | 3450.75 |
| order_date 最小值 | 2024-01-01 |
| order_date 最大值 | 2024-06-07 |

ADS Top 值中保留了原始值，例如 `1,200.50`、`2024-03`、`2024-02-03 10:00:00`，说明清洗归一化没有覆盖原始 `raw_value`。

## 修复后复跑（最终验证）

首轮全链路跑完后，为了避免 SSH 日志流补丁只在小输出上“看起来成功”，又做了一次修复后复跑：

- 开始时间：`2026-12-01 15:44:34`
- 总耗时：`529.5 秒`
- ODS：6 行
- DWD：30 行
- DWS：5 行
- ADS 摘要：1 行
- ADS 列质量：5 行
- ADS Top 值：26 行
- 总单元格 30，非空 28，空值率 `0.066667`
- 转换失败列数 0，高空值率列数 0
- `amount` 最小值 `450.25`，最大值 `3450.75`
- `order_date` 最小值 `2024-01-01`，最大值 `2024-06-07`

最终日志目录：

`F:\20260902\_smoke_stage\logs_after_fix_correct\smoke_sales_151611`

ADS Top 值为 26 行是正确结果：`order_id` 6 个、`order_date` 6 个、`city` 5 个、`amount` 5 个、`quantity` 4 个不同值，合计 26。

## 自动上传到 HDFS 复跑

2026-12-01 又用生产入口 `register_dataset.py` 做了一次真实上传验证，dataset_id 为
`upload_smoke_20261201`。

- 本地标准 CSV：248 字节
- SFTP 到 VM 临时文件：248 字节
- HDFS 文件：`/hdfs/ocean/datasets/upload_smoke_20261201/ods/data.csv`
- `hdfs dfs -stat %b`：248 字节
- 上传完成后 VM 临时文件已删除（`MISSING`）
- manifest 在上传校验成功后生成

随后用修复后的 runner 跑完整四层：

- 总耗时：606.0 秒
- ODS：6 行
- DWD：30 行
- DWS：5 行
- ADS 摘要：1 行
- ADS 列质量：5 行
- ADS Top 值：26 行
- 总单元格 30，非空 28，空值率 `0.066667`
- 类型转换失败：0

最终日志目录：

`F:\20260902\_upload_smoke_stage\logs\upload_smoke_20261201`

## 测试发现并修复的问题

1. **Hive 2.3.7 不接受 ODS DDL 中同时显式写 `quoteChar` 和 `escapeChar` 的 OpenCSVSerde 属性组合。**
   - 只保留 `separatorChar=','`，使用 OpenCSVSerde 默认的引号和转义规则后成功。
   - 已同步修复 `bigdata/file_reader.py` 的上传 DDL 生成器。
2. **虚拟机没有 Python 3，入口脚本默认 `python3` 无法运行。**
   - runner 新增 `--executor ssh`：Windows 侧执行 Python、SFTP 上传 SQL、远程调用 Hive 和远程查行数。
3. **显式 HDFS 路径曾被重复拼接 `/<dataset>/ods`。**
   - 已修复并由精确断言覆盖。
4. **SSH 日志流会在命令退出时截断尾部输出。**
   - 原实现看到 `exit_status_ready()` 就停止读取，但此时通道里仍可能有未读数据。
   - 40 万行压测原来只能收到 356819 行，尾部丢失。
   - 改为阻塞读取到通道 EOF，并验证 40 万行完整收到、日志与返回输出完全一致。

## 复现入口

```powershell
$env:VM_HOST = "192.168.233.131"
$env:VM_USER = "root"
$env:VM_PASSWORD = "<password>"
.\run_pipeline_remote.cmd --dataset smoke_sales_151611 --dry-run
.\run_pipeline_remote.cmd --dataset smoke_sales_151611
```

生成的表保留在测试库：

- `ods_smoke.ds_smoke_sales_151611_ods`
- `dwd_smoke.ds_smoke_sales_151611_dwd_long`
- `dws_smoke.ds_smoke_sales_151611_dws_profile`
- `ads_smoke.ds_smoke_sales_151611_ads_summary`
- `ads_smoke.ds_smoke_sales_151611_ads_column_quality`
- `ads_smoke.ds_smoke_sales_151611_ads_top_values`
