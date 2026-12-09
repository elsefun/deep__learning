# -*- coding: utf-8 -*-
"""图表：ADS 指标 → ECharts 配置。"""
from fastapi import Request
from fastapi.responses import JSONResponse
from app.api_deps import *
from app.web import _ev, _frag, _is_on, _uid   # ★ 下划线名不会被 * 导出
from engines import ocean_charts

router = APIRouter()


@router.get("/charts/all")
def charts_all(refresh: int = 0):
    try:
        data = ocean_charts.build_all_cached(force=bool(refresh))
    except Exception as e:
        applog.log_degraded("一键出图取数失败", repr(e))
        return JSONResponse({"ok": False,
                             "error": "取不到 ADS 数据：%s。先确认 hadoop1 开着、"
                                      "MySQL 3306 可连。" % e})
    payload = {"ok": True}
    payload.update(data)
    return JSONResponse(payload)


@router.get("/charts/one")
def charts_one(metric: str = ""):
    try:
        chart = ocean_charts.chart_payload(metric)
    except Exception as e:
        applog.log_degraded("单张图取数失败（metric=%r）" % metric, repr(e))
        return JSONResponse({"ok": False, "error": str(e)})
    return JSONResponse({"ok": True, "chart": chart})

