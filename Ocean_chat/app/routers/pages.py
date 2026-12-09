# -*- coding: utf-8 -*-
"""页面：首页（整页渲染）。"""
from fastapi import Request
from fastapi.responses import HTMLResponse

from app.services.profile import _profile_groups   # ★ 下划线名，* 不导出
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出
from app.templates import templates
import json

router = APIRouter()


@router.get("/",response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html",
                                      context=_page_context(request))


def _page_context(request, **extra) -> dict:
    """渲染 index.html 需要的**公共**上下文。

    ★ 为什么必须合到一个函数：**有两处**在渲染 index.html —— `/`（首页 / 切完会话跳回来）
      和 `/chat`（整页提交那条老路的兜底）。两边都要带会话列表和历史，各写一份
      就是 C1 那句「两份实现必然漂移」：改了一处忘了另一处，症状是**某一页的抽屉空着**，
      不报错、不崩溃，只是"有时候列表没东西"，查起来最费劲的那种。

    ★ `turns`（历史）和 `sessions`（列表）都从 sessions 那一个 store 出 —— 它们是同一份
      内存的两个切面，不可能对不上。要是让模板自己去读文件拼历史，就会出现
      "列表里有这一段、点进去却是空的"。

    :param extra: /chat 那一路把 question / answer / chunks / … 塞进来。
    """
    uid = _uid(request)
    ctx = {
        "sessions": sessions.list_sessions(uid),
        "turns": sessions.dialog(uid),
        # ★ uid 短码显示在抽屉左下角：uid 要是哪天漂了（换 localhost / 换浏览器），
        #   这个数字会变 —— 那是"我的记忆怎么没了"最早的可见信号。
        "uid_short": (uid or "—")[:8],
        "uid_full": uid or "",
        # ★ F：右上角「我的画像」面板的数据。为什么它**不能省**（路线图 F4）：
        #   画像每轮都在生效，错了会把**每一次**回答都带偏，而用户**看不出来** ——
        #   唯一能发现的办法就是**能看见它**。跟 B-11「兜底必须自报家门」同一条道理：
        #   **不要让一个持续生效的东西隐身。**
        "profile_groups": _profile_groups(uid),
    }
    ctx.update(extra)
    return ctx

