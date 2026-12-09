# -*- coding: utf-8 -*-
# export_to_mysql.py —— ADS 6 张表导出到 MySQL ocean_results（Python2 兼容版）
# 对齐老师 08 分册：Spark JDBC 导出，spark-submit 运行
#
# 这个脚本是在 **VM 上** 跑的（不是本机）：由 vm_export_mysql.py 用 sftp 传上去，
# 再用 spark-submit 提交。为什么不在 Windows 侧做：
#   ① JDBC 驱动在 VM 的 Spark classpath 里已配好，本机没有；
#   ② ADS 表存在 VM 的 Hive metastore 里，必须在那台机器上读。
from pyspark.sql import SparkSession

# 1. 创建 SparkSession，启用 Hive 支持
#    enableHiveSupport() 是关键：不开这个，spark.table("ads_ocean.xxx") 找不到 Hive 表
spark = SparkSession.builder \
    .appName("ExportToMySQL") \
    .enableHiveSupport() \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

# 2. MySQL 连接配置（口令从环境变量读，不写死）
#    useSSL=false：内网明文连接，省握手；characterEncoding=utf8 保证中文列注释不乱码
mysql_url = "jdbc:mysql://localhost:3306/ocean_results?useSSL=false&useUnicode=true&characterEncoding=utf8"
import os
mysql_props = {
    "user": os.environ.get("OCEAN_DB_USER", "root"),
    "password": os.environ.get("OCEAN_DB_PASSWORD", ""),
    "driver": "com.mysql.cj.jdbc.Driver"
}

# 3. 要导出的 6 张 ADS 结果表
#    顺序无所谓，但表名必须和 Ocean_chat/engines/hadoop_vm/ocean_pipeline/ads.sql 里的一致
tables = [
    "temp_annual_trend",
    "vessel_type_distribution",
    "flag_ranking_top20",
    "vessel_size_trend",
    "temp_profile_layer_stats",
    "salinity_profile_layer_stats"
]

# 4. 循环导出每张表
#    mode="overwrite"：每次重跑直接覆盖目标表（ADS 是派生结果，不存在增量合并的需求）
#    df.count() 只是为了把行数打进日志，让 vm_export_mysql.py 的轮询能看到进度
for table in tables:
    print("正在导出: %s" % table)
    df = spark.table("ads_ocean.%s" % table)
    df.write.jdbc(
        url=mysql_url,
        table=table,
        mode="overwrite",
        properties=mysql_props
    )
    print("  完成，共 %d 条数据" % df.count())

print("全部导出完成！")
spark.stop()
