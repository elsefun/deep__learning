# -*- coding: utf-8 -*-
"""uid 中间件：认人。

只有这一处生成 uid —— 四个端点都从 request.state 读，避免"四条路各算一个"。
只在 cookie 不对的时候才种回去：每次都重发的话，uid 就变成一次性的了。
"""
import uuid

from fastapi import Request

from core.session import UID_COOKIE, UID_MAX_AGE, UID_PINNED


async def ensure_uid(request: Request, call_next):
    had = request.cookies.get(UID_COOKIE)
    uid = UID_PINNED or had or uuid.uuid4().hex
    # ★ 挂一份到 request.state 上，给**这一次**请求的端点用。
    #   为什么不能只靠 cookie：浏览器**第一次**来的时候请求里根本没有 cookie ——
    #   中间件是往"回信"上种的，那封信还没发出去呢。端点要是只读 cookie，
    #   第一次访问就拿到空 uid → 这一轮历史落不了盘，用户的"第一句话"凭空消失。
    #   中间件是**唯一**决定"这次算谁"的地方，顺手告诉端点，就不会有两处各算一个。
    request.state.uid = uid
    response = await call_next(request)
    if had != uid:
        # ★ 条件从 `not had` 改成 `had != uid`：钉死之后浏览器里那个旧值是**错的**，
        #   不能留着它跟服务端不一致 —— _verify_e1b.py / _verify_e2.py 是直接读
        #   `s.cookies.get("rag_uid")` 的，以后任何"从 cookie 读身份"的代码都会读到那个漂移值。
        #   顺手纠正过来，让两边永远一致（不是为了再信它）。
        # httponly：JS 不需要读它（也就偷不走）。
        # samesite=lax：本项目同源部署，没有跨站场景，lax 是最省事的稳妥值。
        response.set_cookie(UID_COOKIE, uid, max_age=UID_MAX_AGE,
                            httponly=True, samesite="lax")
    return response

