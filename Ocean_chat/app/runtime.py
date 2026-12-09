# -*- coding: utf-8 -*-
"""进程级单例与重资源 —— 全进程**只有一份**。

★ 为什么单独一个文件：会话 / 记忆 / 画像三个仓库各自持有同一把锁、保护同一个文件。
  一旦出现第二个实例，锁就保护不了对方（两个实例各管各的），
  症状是"偶尔丢一条记忆"，查起来非常绕。所以它们的**构造点必须只有一处**。

★ 重资源（Milvus client / bge）不在这里 import：
  它们由 main_web 在启动期创建后 `runtime.my_embedding = ...` 填进来。
  本文件只 import 纯模块，任何地方 import 它都不会拖进 torch。
"""
from core import memory_store, profile_store
from core.session import SessionStore

sessions = SessionStore()
memories = memory_store.MemoryStore()
profiles = profile_store.ProfileStore()

# 由启动代码填充（见 main_web 的 init 段）
client = None
my_embedding = None

# 启动期填：Jinja2Templates（纯模板渲染，不依赖模型）
templates = None
