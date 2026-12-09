# -*- coding: utf-8 -*-
"""画像：删除一条记录。"""
from fastapi import Form, Request
from fastapi.responses import RedirectResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出

router = APIRouter()


@router.post("/profile/delete")
def profile_delete_endpoint(request: Request, eid: str = Form("")):
    uid = _uid(request)
    if profiles.delete(uid, eid):
        applog.log_event(f"画像删了一条（eid={eid[:12]}）")
    return RedirectResponse("/", status_code=303)

