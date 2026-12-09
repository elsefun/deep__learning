# -*- coding: utf-8 -*-
"""深度思考：ndjson 流式返回分析过程。"""
import time
import traceback
import json

from fastapi import Form, Request
from fastapi.responses import StreamingResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid

router = APIRouter()


@router.post("/chat/think")
async def think_stream_endpoint(request: Request, question: str = Form(...)):
    """流式跑第一次调用（深度思考），用 ndjson 把增量推给浏览器。

    协议用 ndjson（一行一个 JSON），不用 SSE：SSE 那套 data:/event:/空行 的帧格式
    是给"一个连接上跑多种事件流"准备的，我们只有一个流、一种数据，
    前端按行 split 就够 —— 少一层规范就少一层出错的地方。
    """
    # ★ E1-b：历史从服务端读，不再收客户端传的 history_json。
    #   （原先是 trim_history(json.loads(history_json)) —— 客户端递什么就信什么。）
    uid = _uid(request)
    history_msgs = trim_history(sessions.history(uid))

    def gen():
        buf = []
        try:
            for delta in think_question_stream(question, history_msgs):
                buf.append(delta)
                yield json.dumps({"type": "delta", "text": delta},
                                 ensure_ascii=False) + "\n"
            analysis = "".join(buf).strip()
            # ★ E1-b：把算好的分析**存在服务端**，供紧接着的 /chat(或 /chat/stream) 取用。
            #   以前是让浏览器用隐藏字段带回去的 —— 客户端能改的东西进了系统提示词，
            #   就是提示词注入。现在客户端连碰都碰不到。
            sessions.set_analysis(uid, analysis)
            # 这一条仍然发给前端：它要用来判断"思考这一跳成功了没"，
            # 内容本身它已经逐字显示了，不靠这条。
            yield json.dumps({"type": "done", "analysis": analysis},
                             ensure_ascii=False) + "\n"
        except NotImplementedError:
            # 本地引擎还没做流式。明确告诉前端"别等了"，它会照常提交表单走老路。
            # 注意这里是 yield 一条消息、不是返回 500 —— 前端得能收到并优雅退场。
            yield json.dumps({"type": "unsupported"}, ensure_ascii=False) + "\n"
        except Exception as e:
            # 出错也一样：告诉前端，让它退回整页提交（那边会正经报一次错，
            # 页面上也能看到原因）。这里要是抛出去，用户只会看到"思考区卡住了"。
            yield json.dumps({"type": "error", "message": repr(e)},
                             ensure_ascii=False) + "\n"

    # 同步生成器，Starlette 会把它放进线程池里跑（不会阻塞事件循环）
    return StreamingResponse(gen(), media_type="application/x-ndjson")

