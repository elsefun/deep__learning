# -*- coding: utf-8 -*-
"""大数据任务：状态 / 结果 / 重试。"""
from fastapi import Form, Request
from fastapi.responses import JSONResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出
from bigdata import jobs as bigdata_jobs

router = APIRouter()


@router.get("/bigdata/status")
def bigdata_status_endpoint(job_id: str = "", file_id: str = "", dataset_id: str = ""):
    """给前端轮询用；聊天里的模型走 bigdata_status 工具。"""
    try:
        job = bigdata_jobs.job_public(job_id=job_id, file_id=file_id, dataset_id=dataset_id)
        return JSONResponse({"ok": True, "job": job})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        applog.log_degraded("查询大数据任务状态失败", repr(exc))
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@router.get("/bigdata/result")
def bigdata_result_endpoint(dataset_id: str = ""):
    """给前端结果面板用：返回 ADS 摘要 / 列质量 / Top 值。"""
    try:
        payload = bigdata_jobs.dataset_payload(dataset_id)
        return JSONResponse({"ok": True, **payload})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        applog.log_degraded("读取大数据 ADS 结果失败", repr(exc))
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@router.post("/bigdata/retry")
def bigdata_retry_endpoint(file_id: str = Form(...)):
    """前端失败任务的一键重试：为同一个文件创建新任务。"""
    try:
        text = bigdata_jobs.process_upload(file_id, retry=True)
        job = bigdata_jobs.find_job_by_file(file_id)
        if not job:
            raise ValueError("重试后找不到任务记录")
        return JSONResponse({"ok": True, "message": text,
                             "job": bigdata_jobs.job_public(job_id=job["job_id"])})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        applog.log_degraded("重试大数据任务失败", repr(exc))
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


def _bigdata_autostart(card):
    """上传成功后自动提交后台注册。失败只降级成一段状态，绝不让上传本身失败。"""
    ok, reason = bigdata_jobs.should_auto_start(card)
    if not ok:
        return {"status": "skipped", "reason": reason}
    card_path = Path(str(card.get("path") or "")).parent / "card.json"
    try:
        job = bigdata_jobs.start_for_card(
            card_path=card_path,
            file_id=card.get("file_id"),
            display_name=card.get("name"),
        )
    except ValueError as exc:
        # 多工作表 / 空 CSV 这类是"这张卡本身不能入仓"，不是服务故障。
        return {"status": "skipped", "reason": "invalid_card", "error": str(exc)}
    except Exception as exc:
        applog.log_degraded("上传后自动创建大数据任务失败", repr(exc))
        return {"status": "error", "error": str(exc)}
    return {"job_id": job.get("job_id"), "dataset_id": job.get("dataset_id"),
            "status": job.get("status")}


def _safe_bigdata_brief(file_id):
    try:
        return bigdata_jobs.brief_for_file(file_id)
    except Exception:
        return None

