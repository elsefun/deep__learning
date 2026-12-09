# -*- coding: utf-8 -*-
"""会话：新建 / 切换。"""
from fastapi import Form, Request
from fastapi.responses import RedirectResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出

router = APIRouter()


@router.post("/session/new")
def new_session_endpoint(request: Request):
    uid = _uid(request)
    # ★ F：**离开这一段**这个动作，就是画像的抽取时机之一。
    #   必须摆在 new_session **前面** —— 切完再取就取到新那一段（空的）了。
    #   摆在这儿不是随手放的：这是全项目**唯一**"一段会话真的结束了"的地方
    #   （路线图 F3 说的"每次会话结束时"在代码里只有这一个对应物；
    #    另一条路 `select` 只是切走，也是离开，所以那边也要调）。
    profile_on_leave(uid)
    sessions.new_session(uid)
    return RedirectResponse("/", status_code=303)


@router.post("/session/select")
def select_session_endpoint(request: Request, sid: str = Form("")):
    uid = _uid(request)
    # ★ F：切走也是"离开这一段"，同样要抽一次（理由同 /session/new）。
    #   ⚠️ 点了**当前**那一段不算离开 —— 不加这道判断的话，用户在抽屉里
    #      随手点一下当前会话就会触发一次抽取，那是纯浪费（而且会写一次水位线）。
    if sid and sid != sessions.current_sid(uid):
        profile_on_leave(uid)
    if not sessions.select(uid, sid):
        # B-11：静默降级必须上报自身。走到这里只有两种可能 ——
        # 页面是旧的（那条会话在别的浏览器 / 已经被重建过），或者有人在乱传 sid。
        # 两种都该在 logs/app.log 留一行；界面上不报错（跳回列表就是了，用户自己会看见）。
        applog.log_degraded("会话切换失败（sid 不属于这个 uid 或已不存在）",
                            f"sid={sid[:12]}")
    return RedirectResponse("/", status_code=303)

