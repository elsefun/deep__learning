# -*- coding: utf-8 -*-
"""探针：中间件写在 request.state 上的东西，端点里读得到吗？"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import uuid
from fastapi import FastAPI, Request, Form
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.testclient import TestClient
from core.session import UID_COOKIE, UID_MAX_AGE

app = FastAPI()

@app.middleware("http")
async def ensure_uid(request: Request, call_next):
    had = request.cookies.get(UID_COOKIE)
    uid = had or uuid.uuid4().hex
    request.state.uid = uid
    response = await call_next(request)
    if not had:
        response.set_cookie(UID_COOKIE, uid, max_age=UID_MAX_AGE, httponly=True, samesite="lax")
    return response

@app.get("/sync")
def sync_ep(request: Request):
    return PlainTextResponse(f"端点看到 uid={getattr(request.state,'uid','<没有>')}")

@app.post("/streaming")
def streaming_ep(request: Request, q: str = Form(...)):
    def gen():
        yield f"流式端点看到 uid={getattr(request.state,'uid','<没有>')}\n"
    return StreamingResponse(gen(), media_type="text/plain")

# ① 全新 client（请求里没 cookie）
c1 = TestClient(app)
r = c1.get("/sync")
uid_on_cookie = r.headers.get("set-cookie", "").split(";")[0].split("=")[-1]
print("① 同步端点 :", r.text)
print("   响应种的  :", uid_on_cookie[:32])
print("   两边一致吗:", uid_on_cookie[:32] in r.text)

c2 = TestClient(app)
r2 = c2.post("/streaming", data={"q": "x"})
print("② 流式端点 :", r2.text.strip())

# ③ 带着 cookie 再来（第二次访问）
c3 = TestClient(app)
c3.cookies.set(UID_COOKIE, "deadbeef")
print("③ 带 cookie :", c3.get("/sync").text)

# ④ 非 httponly 之外：确认第二次请求不再种
r4 = c3.get("/sync")
print("④ 第二次还会重种吗:", "有" if r4.headers.get("set-cookie") else "没有")
