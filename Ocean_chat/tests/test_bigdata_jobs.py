# -*- coding: utf-8 -*-
"""大数据后台任务的最小回归网。

不连虚拟机、不启动 Hive：这里量的是“任务记录/状态流转/幂等/安全边界”，
真实 HDFS + 四层链路由 test_pipeline_engine.py 和 staging 冒烟报告负责。
"""
import ast
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from bigdata import jobs


def extract_main_web(name, ns):
    """从 main_web.py + app/ 里找函数（2026-12 重构后函数会搬家）。"""
    paths = [BASE / "main_web.py"] + sorted((BASE / "app").rglob("*.py"))
    for path in paths:
        if not path.exists():
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                node.decorator_list = []
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
                return ns[name]
    raise AssertionError("main_web.py / app 里找不到函数 %s" % name)

_OK, _FAIL = [], []


def check(name, cond, detail=None):
    (_OK if cond else _FAIL).append(name)
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond or detail is None else "   <<< %r" % (detail,)))


tmp = Path(tempfile.mkdtemp(prefix="bigdata_jobs_"))
try:
    jobs.configure(job_dir=tmp / "jobs", log_dir=tmp / "logs")
    folder = tmp / "upload"
    folder.mkdir()
    (folder / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    card = {
        "file_id": "abc123def456", "name": "销售数据.csv", "kind": "table",
        "rows": 1, "cols": 2, "path": str(folder / "original.csv"),
        "csv_path": str(folder / "data.csv"),
        "landing": {"dir": str(folder), "files": [{"csv": "data.csv", "cols": 2}]},
    }
    (folder / "card.json").write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")

    print("=== 1. 上传后是否自动入仓 ===")
    ok, reason = jobs.should_auto_start(card)
    check("单表 table 卡可以自动入仓", ok and reason == "", (ok, reason))
    check("PDF 卡不自动入仓", jobs.should_auto_start({**card, "kind": "pdf"}) == (False, "not_table"))
    check("多工作表不自动入仓", jobs.should_auto_start({
        **card, "landing": {"dir": str(folder), "files": [{"csv": "a.csv"}, {"csv": "b.csv"}]},
    }) == (False, "multi_sheet"))
    check("转 CSV 失败不自动入仓", jobs.should_auto_start({
        **card, "landing_error": "boom",
    }) == (False, "landing_error"))

    class _FakeJobs:
        calls = []

        @staticmethod
        def should_auto_start(c):
            return jobs.should_auto_start(c)

        @classmethod
        def start_for_card(cls, **kwargs):
            cls.calls.append(kwargs)
            return {"job_id": "bg_0123456789ab", "dataset_id": "upload_abc123def456",
                    "status": "queued"}

    class _FakeLog:
        @staticmethod
        def log_degraded(*a, **k):
            return None

    ns = {"Path": Path, "bigdata_jobs": _FakeJobs, "applog": _FakeLog}
    autostart = extract_main_web("_bigdata_autostart", ns)
    info = autostart(card)
    check("单表上传后真的调 start_for_card", len(_FakeJobs.calls) == 1, _FakeJobs.calls)
    check("上传响应带 job_id / dataset_id", info.get("job_id") == "bg_0123456789ab"
          and info.get("dataset_id") == "upload_abc123def456", info)
    _FakeJobs.calls.clear()
    info = autostart({**card, "kind": "pdf"})
    check("非表格只返回 skipped，不启动任务", info.get("status") == "skipped"
          and not _FakeJobs.calls, info)

    fb = {"re": re, "TOOL_SEARCH": "search_knowledge", "TOOL_DIRECT": "direct_answer",
          "TOOL_BIGDATA_PROCESS": "bigdata_process", "TOOL_BIGDATA_STATUS": "bigdata_status",
          "TOOL_BIGDATA_RESULT": "bigdata_result",
          "BIGDATA_HINTS": ("大数据", "四层", "入仓", "数仓", "数据仓库", "ods", "dwd", "dws",
                            "数据集", "跑完", "任务进度", "处理进度", "这个文件跑", "跑一遍这个文件"),
          "OCEAN_HINTS": ("海洋", "海水")}
    fallback = extract_main_web("_fallback_route", fb)
    name, args = fallback("帮我处理这个文件", "file_id=abc123def456 ｜ 销售数据.csv")
    check("模型 JSON 失败时，『处理这个文件』仍会落到 bigdata_process",
          (name, args) == ("bigdata_process", {"file_id": "abc123def456"}), (name, args))
    name, args = fallback("刚才那个跑完了吗", "file_id=abc123def456")
    check("『跑完了吗』落到 bigdata_status",
          (name, args) == ("bigdata_status", {"file_id": "abc123def456"}), (name, args))
    name, args = fallback("这个数据集的结果怎么样", "file_id=abc123def456")
    check("『数据集结果』落到 bigdata_result 并抄出 dataset_id",
          (name, args) == ("bigdata_result", {"dataset_id": "upload_abc123def456"}), (name, args))
    name, args = fallback("刚才那个任务失败了，重试一下", "file_id=abc123def456")
    check("『重试』落到 bigdata_process 并带 retry=true",
          (name, args) == ("bigdata_process", {"file_id": "abc123def456", "retry": True}), (name, args))
    name, args = fallback("你好", "")
    check("普通闲聊仍然 direct_answer", (name, args) == ("direct_answer", {}), (name, args))

    print("=== 2. dataset_id 安全边界 ===")
    check("file_id -> 稳定 dataset_id", jobs.dataset_id_for_file("abc123def456") == "upload_abc123def456")
    try:
        jobs.dataset_id_for_file("../etc/passwd")
        check("非法 file_id 被拒", False)
    except ValueError as e:
        check("非法 file_id 被拒", "file_id 格式" in str(e), e)
    try:
        jobs.dataset_result("BAD")
        check("非法 dataset_id 在查 Hive 之前就被拒", False)
    except ValueError as e:
        check("非法 dataset_id 在查 Hive 之前就被拒", "dataset_id" in str(e), e)

    print("=== 3. 创建任务 + 幂等 ===")
    real_launch = jobs._launch_worker
    jobs._launch_worker = lambda *a, **k: None
    j1 = jobs.start_for_card(folder / "card.json", "abc123def456")
    j2 = jobs.start_for_card(folder / "card.json", "abc123def456")
    check("第一次创建 job_id", j1["job_id"].startswith("bg_"), j1["job_id"])
    check("同一个 file_id 重复提交返回同一个任务", j1["job_id"] == j2["job_id"])
    check("任务落盘只有一份", len(list((tmp / "jobs").glob("bg_*.json"))) == 1)
    check("初始状态是 queued", j1["status"] == "queued", j1["status"])

    print("=== 4. 状态流转（解析 runner 的真实输出标记）===")
    jid = j1["job_id"]
    jobs._ingest_line(jid, "[plan] dataset=upload_abc123def456 nodes=4")
    check("注册完成 -> registered", jobs._read_job(jid)["status"] == "registered")
    jobs._ingest_line(jid, "[run] upload_abc123def456 / ods.raw executor=ssh -> x")
    check("进入 ODS 层", jobs._read_job(jid)["status"] == "ods")
    jobs._ingest_line(jid, "[verify] upload_abc123def456 / ods.raw rows=6")
    jobs._ingest_line(jid, "[run] upload_abc123def456 / dwd.normalize executor=ssh -> x")
    jobs._ingest_line(jid, "[verify] upload_abc123def456 / dwd.normalize rows=30")
    job = jobs._read_job(jid)
    check("ODS 行数被记下", job["rows"].get("ods") == 6, job["rows"])
    check("进入 DWD 层", job["status"] == "dwd", job["status"])
    check("DWD 行数被记下", job["rows"].get("dwd") == 30, job["rows"])
    jobs._ingest_line(jid, "[all-done] datasets=1 elapsed=606.0s")
    check("[all-done] 不提前把任务标成 done", jobs._read_job(jid)["status"] != "done")

    print("=== 5. 完成后的摘要 / 失败信息 ===")
    jobs._update(jid, status="done", stage="done", stage_index=4,
                 ads_summary={"row_count": 1, "column_count": 2, "total_cells": 2,
                              "non_blank_cells": 2, "blank_rate": 0.0,
                              "columns_with_cast_failures": 0,
                              "columns_with_high_blank_rate": 0,
                              "measured_at": "2026-12-01 12:00:00"})
    text = jobs.job_status(file_id="abc123def456")
    check("按 file_id 能查到任务", "bg_" in text and "upload_abc123def456" in text, text[:160])
    check("完成后状态带 ADS 摘要", "ADS 摘要" in text and "空值率" in text, text)
    check("完成态不再提示‘稍后再问’", "稍后再问" not in text, text)
    check("brief 给前端的状态是 done", jobs.brief_for_file("abc123def456")["status"] == "done")

    print("=== 5b. ADS 结果缓存（一次 Hive 启动，后续读缓存）===")
    sample = {
        "dataset_id": "upload_abc123def456",
        "summary": jobs._read_job(jid)["ads_summary"],
        "quality": [["1", "a", "string", "1", "0.0", "1", "-", "-", "-", "0"]],
        "top": [["a", "x", "1", "1"]],
    }
    jobs._update(jid, ads_result=sample)

    def _no_hive(_ds):
        raise AssertionError("有缓存时不应再启动 Hive")

    real_bundle = jobs._query_ads_bundle
    jobs._query_ads_bundle = _no_hive
    try:
        text = jobs.dataset_result("upload_abc123def456")
        check("有缓存时 dataset_result 不再启动 Hive（默认 digest）",
              "upload_abc123def456" in text and "空值率" in text and len(text) <= 900,
              (len(text), text))
        full = jobs.dataset_result("upload_abc123def456", section="all")
        check("section=all 仍能取完整文本",
              "a [string]" in full and "Top 值" in full, full)
        top_text = jobs.dataset_result("upload_abc123def456", section="top")
        check("section=top 只回 Top 值",
              "x（1 次）" in top_text and "列质量" not in top_text, top_text)
        col_text = jobs.dataset_result("upload_abc123def456", section="column", column="a")
        check("section=column 回单列统计",
              "列 a" in col_text and "x（1 次）" in col_text, col_text)
        try:
            jobs.dataset_result("upload_abc123def456", section="column", column="不存在")
            check("未知列被拒", False)
        except ValueError as exc:
            check("未知列被拒并列出可用列", "可用列：a" in str(exc), exc)
        try:
            jobs.dataset_result("upload_abc123def456", section="bad")
            check("非法 section 被拒", False)
        except ValueError as exc:
            check("非法 section 被拒", "section 只能是" in str(exc), exc)
    finally:
        jobs._query_ads_bundle = real_bundle

    jobs._update(jid, ads_result=None)
    calls = []

    def _fake_bundle(ds):
        calls.append(ds)
        return sample

    jobs._query_ads_bundle = _fake_bundle
    try:
        jobs.dataset_result("upload_abc123def456")
        jobs.dataset_result("upload_abc123def456")
        check("无缓存时只查一次 Hive，第二次直接读缓存", len(calls) == 1, calls)
        check("查询结果写回任务记录",
              (jobs._read_job(jid).get("ads_result") or {}).get("summary") is not None)
        payload = jobs.dataset_payload("upload_abc123def456")
        check("dataset_payload 返回结构化摘要 / 列质量 / Top",
              payload["summary"]["row_count"] == 1
              and len(payload["quality"]) == 1 and len(payload["top"]) == 1, payload)
    finally:
        jobs._query_ads_bundle = real_bundle

    # ---- 5c. 动作文本回灌：大数据工具放宽到 1800，普通工具仍是 500 ----
    fn = extract_main_web("_render_action_block", {})
    block = fn([
        {"tool": "bigdata_result", "text": "x" * 3000},
        {"tool": "calculate", "text": "y" * 3000},
    ])
    check("大数据动作文本上限 1800", block.count("x") == 1800, block.count("x"))
    check("普通动作仍限 500", block.count("y") == 500, block.count("y"))

    jobs._update(jid, status="failed", stage="failed", error="Hive 退出码 2：表不存在")
    text = jobs.job_status(job_id=jid)
    check("失败原因原样可见", "Hive 退出码 2" in text, text)

    print("=== 6. process_upload 文案 + 不阻塞 ===")
    jobs._card_for_file = lambda fid: (card, folder / "card.json")
    # 上面刚把任务改成 failed；清掉记录，模拟新文件
    for p in (tmp / "jobs").glob("bg_*.json"):
        p.unlink()
    jobs._launch_worker = lambda *a, **k: None
    text = jobs.process_upload("abc123def456")
    check("提交文案带 job_id", "job_id：" in text and "bg_" in text, text)
    check("提交文案带 dataset_id", "dataset_id：upload_abc123def456" in text, text)
    check("提交文案明确说后台运行", "后台运行" in text and "不会阻塞" in text, text)

    print("=== 6b. 队列：两个任务不并发 ===")
    for p in (tmp / "jobs").glob("bg_*.json"):
        p.unlink()
    jobs._ACTIVE.clear()
    events = []

    def fake_stage(job_id, cmd, stage, title, env):
        events.append(("start", job_id, time.monotonic()))
        time.sleep(0.12)
        events.append(("end", job_id, time.monotonic()))

    jobs._run_stage = fake_stage
    jobs._subprocess_env = lambda: {}
    jobs._load_spec = lambda ds: {"dataset_id": ds}
    jobs._table_names = lambda spec: {"ads": "ads", "ads_quality": "quality", "ads_top": "top"}
    jobs._query_ads_bundle = lambda ds: {
        "dataset_id": ds,
        "summary": {"row_count": 1, "column_count": 2, "total_cells": 2,
                    "non_blank_cells": 2, "blank_rate": 0.0,
                    "columns_with_cast_failures": 0,
                    "columns_with_high_blank_rate": 0,
                    "measured_at": "2026-12-01 12:00:00"},
        "quality": [], "top": [],
    }
    jobs._launch_worker = real_launch
    qa = jobs.start_for_card(folder / "card.json", "queueone")
    qb = jobs.start_for_card(folder / "card.json", "queuetwo")
    deadline = time.time() + 5
    while time.time() < deadline:
        ja, jb = jobs._read_job(qa["job_id"]), jobs._read_job(qb["job_id"])
        if ja and jb and ja.get("status") == "done" and jb.get("status") == "done":
            break
        time.sleep(0.03)
    ja, jb = jobs._read_job(qa["job_id"]), jobs._read_job(qb["job_id"])
    check("排队两个任务都能跑完", ja.get("status") == "done" and jb.get("status") == "done",
          (ja.get("status"), jb.get("status")))

    def window(job_id):
        starts = [t for kind, jid, t in events if kind == "start" and jid == job_id]
        ends = [t for kind, jid, t in events if kind == "end" and jid == job_id]
        return (min(starts), max(ends)) if starts and ends else (0, 0)

    wa, wb = window(qa["job_id"]), window(qb["job_id"])
    overlap = wa[0] < wb[1] and wb[0] < wa[1]
    check("两个任务的四层执行没有重叠（全局单槽）", not overlap, (wa, wb))

    print("=== 6c. 失败任务重试 ===")
    check("retry='false' 不会被 bool() 误判成 True",
          jobs._as_bool("false") is False and jobs._as_bool("true") is True)
    for p in (tmp / "jobs").glob("bg_*.json"):
        p.unlink()
    jobs._ACTIVE.clear()
    jobs._launch_worker = lambda *a, **k: None
    old = jobs.start_for_card(folder / "card.json", "retryfile")
    jobs._update(old["job_id"], status="failed", stage="failed",
                 message="处理失败", error="boom")
    text = jobs.process_upload("retryfile", retry=True)
    new = jobs.find_job_by_file("retryfile")
    check("重试创建了新的 job_id", new["job_id"] != old["job_id"], (old["job_id"], new["job_id"]))
    check("重试任务重新排队", new.get("status") == "queued", new.get("status"))
    check("重试文案明确说明是重试", "重试" in text, text)
    count = len(list((tmp / "jobs").glob("bg_*.json")))
    text2 = jobs.process_upload("retryfile", retry=True)
    new2 = jobs.find_job_by_file("retryfile")
    check("排队中的任务不会被重复创建",
          new2["job_id"] == new["job_id"]
          and len(list((tmp / "jobs").glob("bg_*.json"))) == count, (new2["job_id"], count))
    check("重复提交文案说明没有重复提交", "没有重复提交" in text2, text2)

    print("=== 7. 前端接线 ===")
    html = (BASE / "web" / "index.html").read_text(encoding="utf-8")
    for token in ("id=\"bdJobs\"", "id=\"bdModal\"", "/bigdata/status",
                  "/bigdata/result", "/bigdata/retry", "ocean:upload", "ocean:uploads"):
        check("首页包含 %s" % token, token in html)
    # 2026-12 重构：端点搬进 app/routers/，路由注册看 router 文件
    rr = (BASE / "app" / "routers" / "bigdata.py").read_text(encoding="utf-8")
    check("bigdata 路由注册了 /bigdata/result", '@router.get("/bigdata/result")' in rr)
    check("bigdata 路由注册了 /bigdata/retry", '@router.post("/bigdata/retry")' in rr)

finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\n结果：%d 通过，%d 失败" % (len(_OK), len(_FAIL)))
if _FAIL:
    print("失败项：" + "；".join(_FAIL))
    sys.exit(1)
