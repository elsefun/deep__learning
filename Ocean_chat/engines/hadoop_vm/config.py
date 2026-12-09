# -*- coding: utf-8 -*-
"""Hadoop VM 连接配置。

默认值沿用原脚本，可用环境变量覆盖，避免把口令写死在新代码里：
    OCEAN_VM_HOST / OCEAN_VM_PORT / OCEAN_VM_USER / OCEAN_VM_PASSWORD
    OCEAN_DATA_ROOT  (本机数据根目录，默认 F:\海洋大数据)

作用：整个 engines/hadoop_vm 里所有脚本的唯一配置来源 ——
上层 jobs.py 的 _ensure_vm_env() 也是从这里读，读不到才退回环境变量。
"""
import os

# ── 连接四件套：全部「环境变量优先，否则用默认值」
HOST = os.environ.get("OCEAN_VM_HOST", "192.168.233.131")   # 虚拟机 IP
PORT = int(os.environ.get("OCEAN_VM_PORT", "22"))           # SSH 端口
USER = os.environ.get("OCEAN_VM_USER", "root")              # 登录用户
PASSWORD = os.environ.get("OCEAN_VM_PASSWORD", "")    # 口令（仅内网实验环境）

# ── 本机侧路径：原始数据在 Windows 的 F 盘，脚本从这里读 CSV 再上传到 VM
DATA_ROOT = os.environ.get("OCEAN_DATA_ROOT", r"F:\海洋大数据")
PROCESSED_DIR = os.path.join(DATA_ROOT, "processed")   # 处理后的中间产物目录
SCRIPTS_DIR = DATA_ROOT                                # 脚本目录（沿用原有布局）
REMOTE_APP = "/app/data"                               # 远端存放 SQL / 日志的目录

__all__ = ["HOST", "PORT", "USER", "PASSWORD", "DATA_ROOT", "PROCESSED_DIR", "SCRIPTS_DIR", "REMOTE_APP"]
