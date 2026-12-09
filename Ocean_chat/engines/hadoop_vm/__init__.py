# -*- coding: utf-8 -*-
"""Hadoop 虚拟机运维脚本包（从 F:\\海洋大数据\\scripts 迁移）。

- 连接配置见 config.py
- 通用执行入口见 vm_ssh.run(cmd)
- SQL 与配置资源在本目录的 sql/ 与 standalone/
- 详细索引见 README.md
"""
from .config import HOST, PORT, USER, PASSWORD, DATA_ROOT, PROCESSED_DIR, REMOTE_APP  # noqa: F401
