# -*- coding: utf-8 -*-
"""端点共用的依赖入口（等价于 FastAPI 的 "deps" 模块）。

★ 集中在这一处，是为了让 router 文件只剩端点本身 —— 一眼能看出"这个路由碰了哪些东西"。
   如果哪天某个路由用了不该用的东西（比如直接读 memories），改这里就会被所有路由看见。
"""
from fastapi import APIRouter

from app import runtime
from app.agent.guard import _guard_ask
from app.agent.loop import agent_loop
from app.agent.tools.runner import run_tool, run_tool_sync
from app.config import *
from app.services.generation import *
from app.services.memory import *
from app.services.profile import *
from app.services.retrieval import rag_pipeline
from app.services.turns import log_turn, trim_history
from app.web import _ev, _frag, _is_on, _uid
from core import applog, upload_store

if ENGINE == "online":
    from engines.Ocean_RAG_online import STREAM_OK
else:
    from engines.Ocean_RAG import STREAM_OK
from bigdata import jobs as bigdata_jobs
from engines import ocean_charts

sessions = runtime.sessions
memories = runtime.memories
profiles = runtime.profiles
