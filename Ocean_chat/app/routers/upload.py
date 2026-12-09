# -*- coding: utf-8 -*-
"""上传：文件解析与文件卡片。"""
from fastapi import File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from bigdata import file_reader
from fastapi.responses import HTMLResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出
from app.routers.bigdata import _bigdata_autostart, _safe_bigdata_brief
from core import upload_store

router = APIRouter()


@router.post("/upload")
def upload_endpoint(request: Request, file: UploadFile = File(...)):
    uid = _uid(request)
    sid = sessions.current_sid(uid) or sessions.ensure(uid)
    # 多读 1 字节只是为了判断"超没超上限"，不是要把 50MB 全吞进内存再拒绝。
    data = file.file.read(file_reader.MAX_BYTES + 1)
    try:
        card = file_reader.store_upload(uid, file.filename or "upload", data)
        upload_store.add(uid, sid, card)
    except ValueError as e:
        # 跟 run_tool 里 PURE_TOOLS 的约定一致：这类错误是**给用户看的一句话**，
        # 不是 500。前端直接把它显示在文件卡旁边。
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    # ★ 自动注册是"上传之后"的副作用：文件卡已经挂好，入仓失败也不能回滚上传。
    #   这就是为什么这里只返回一个 bigdata 状态，而不是把异常抛给浏览器。
    bigdata = _bigdata_autostart(card)
    return JSONResponse({
        "ok": True, "file_id": card["file_id"], "name": card.get("name"),
        "kind": card.get("kind", ""), "rows": card.get("rows"),
        "cols": card.get("cols"), "size": card.get("size", 0),
        "csv": bool(card.get("csv_path")),
        "csv_files": len((card.get("landing") or {}).get("files") or []),
        "brief": upload_store.brief(uid, sid),
        "bigdata": bigdata,
    })


@router.get("/upload/list")
def upload_list(request: Request):
    """刷新页面后把文件卡恢复出来 —— 服务端才是真源。"""
    uid = _uid(request)
    sid = sessions.current_sid(uid)
    cards = upload_store.list_cards(uid, sid) if sid else []
    return JSONResponse({"ok": True, "files": [
        {"file_id": c.get("file_id"), "name": c.get("name"), "kind": c.get("kind"),
         "rows": c.get("rows"), "cols": c.get("cols"), "size": c.get("size", 0),
         "csv": bool(c.get("csv_path")),
         "csv_files": len((c.get("landing") or {}).get("files") or []),
         "bigdata": _safe_bigdata_brief(c.get("file_id"))}
        for c in cards]})


@router.post("/upload/delete")
def upload_delete(request: Request, file_id: str = Form(...)):
    uid = _uid(request)
    sid = sessions.current_sid(uid)
    ok = upload_store.remove(uid, sid, file_id) if sid else False
    return JSONResponse({"ok": ok})

