# -*- coding: utf-8 -*-
"""Web 层的小工具：ndjson 编码、卡片渲染、开关解析、uid。

★ 卡片在**服务端**渲染（Jinja），前端只 innerHTML —— 同一张卡不写两份实现。
"""
import json

from fastapi import Request

from app.templates import templates
from core import applog


def _ev(obj) -> str:
    """把一条事件编成 ndjson 的一行。

    ensure_ascii=False：转义成 \\uXXXX 前端照样能解析，但**控制台里看不懂** ——
    出问题时要拿真请求去比对，能直接读出中文省一轮排查。
    """
    return json.dumps(obj, ensure_ascii=False) + "\n"


def _frag(name, **ctx) -> str:
    """把一张卡渲染成 HTML 字符串 —— 流式时把"卡"本身发到浏览器。

    ★ 为什么卡要在**服务端**渲染（而不是让 JS 拼）：
      否则同一张卡就有两份实现（Jinja 一份、JS 一份），改一处必漏一处 ——
      这正是 C1 记下的"两份实现必然漂移"。所以模板拆成了 _frag_*.html，
      index.html（整页渲染）和流式端点**共用同一份**。
      前端那边就只剩一句 innerHTML 塞进去，一个标签都不用自己造。

    渲染失败不让整轮问答挂掉：少一张卡比答不出来强。但**必须留痕** ——
    "为什么这次页面上少了资料卡"得查得到（C3 那条：失败必须可见）。

    返回空串时：调用方**照发**那条事件（事件里 html 是空的），前端 addCard 见到空串
    就直接不建卡 —— 少的是卡，不是整轮问答。多一条空事件在线上是无害的，
    而在服务端加一个 if 把它拦掉，只是把同一个判断写两遍。
    """
    try:
        return templates.get_template(name).render(**ctx)
    except Exception as e:
        applog.log_degraded(f"渲染卡片模板 {name} 失败 → 返回空串（页面上少这张卡）", repr(e))
        return ""


def _is_on(value) -> bool:
    """把前端开关的值转成 bool。

    浏览器里勾选框【不勾时什么都不提交】，后端就分不清"关掉了"和"压根没这个字段"，
    所以前端没让勾选框直接带 name，而是用隐藏字段显式带 "1"/"0" 过来（见 index.html）。
    这里顺手把几种常见写法都认了，以后换控件也不用改后端。
    """
    return str(value).strip().lower() in ("1", "on", "true", "yes")


def _uid(request: Request) -> str:
    """拿这次请求的 uid（中间件放在 request.state 上的那个）。

    ⚠️ 为什么绕一层 getattr，不直接 `request.state.uid`：
      两把尺子（test_agent_plumbing / test_degradation）是用 ast 把端点函数**抠出来**、
      塞一个假 Request 进去跑的 —— 那上面**没有中间件**，也就没有 state。
      这里直接读会 AttributeError，于是尺子会红在一个跟它要测的东西毫无关系的地方。

    拿不到就返回空串：会话功能降级成"没有历史"，端点照常跑完。
    （降级的前提是降完之后还能干活 —— 这是本项目一以贯之的那条。）
    """
    return getattr(getattr(request, "state", None), "uid", "") or ""

