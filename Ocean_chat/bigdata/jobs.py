# -*- coding: utf-8 -*-
"""后台大数据任务：把一次上传变成可查询的 ODS -> DWD -> DWS -> ADS 任务。

为什么要有这一层，而不是让工具直接调用 register_dataset / pipeline_runner：

  · 注册要传 CSV 到 HDFS，四层要跑 Hive，真实耗时是分钟级。把它塞进一次
    tool 调用，用户会在聊天框前面等十分钟，服务端线程也被占住。
  · agent 需要的是“任务编号 + 当前阶段 + 失败原因”，不是一段同步阻塞。
  · 上传接口和聊天工具会同时触发同一份文件，必须有按 file_id 的幂等。

边界：
  · 模型不能传 SQL、不能传 shell 命令；这里只接受 file_id / dataset_id。
  · dataset_id 必须过 DATASET_RE；表名由 dataset.json 派生的 table_prefix 决定。
  · 注册成功之前不写 manifest；这一点由 register_dataset.py 保证，这里只调用它。
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE_ROOT = ROOT / "engines" / "hadoop_vm" / "pipeline_engine"
DEFAULT_JOB_DIR = ROOT / "data" / "bigdata_jobs"
DEFAULT_LOG_DIR = ROOT / "logs" / "bigdata"

DATASET_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
JOB_RE = re.compile(r"^bg_[0-9a-f]{12}$")
DB_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

TERMINAL = frozenset(("done", "failed"))
RUNNING = frozenset(("queued", "registering", "registered", "ods", "dwd", "dws", "ads"))
LAYERS = ("ods", "dwd", "dws", "ads")
STAGE_LABEL = {
    "queued": "排队中",
    "registering": "上传 HDFS / 注册数据集",
    "registered": "已注册，准备执行四层",
    "ods": "ODS 原始层",
    "dwd": "DWD 标准化层",
    "dws": "DWS 主题汇总层",
    "ads": "ADS 指标层",
    "done": "已完成",
    "failed": "失败",
}
STATUS_LABEL = {
    "queued": "排队中",
    "registering": "注册中",
    "registered": "已注册",
    "ods": "ODS 执行中",
    "dwd": "DWD 执行中",
    "dws": "DWS 执行中",
    "ads": "ADS 执行中",
    "done": "已完成",
    "failed": "失败",
}

_LOCK = threading.RLock()
_HIVE_LOCK = threading.Lock()
_PIPELINE_SLOT = threading.Lock()   # 四层管道一次只跑一个，保护 3.7GB 虚拟机
_ACTIVE = {}
_JOB_DIR_OVERRIDE = None
_LOG_DIR_OVERRIDE = None
_ENGINE_ROOT_OVERRIDE = None


def _now():
    """当前时间字符串 YYYY-MM-DD HH:MM:SS，所有任务时间戳统一用这个格式（可直接字符串比大小）。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _job_dir():
    """任务 JSON 的目录：覆盖值 > 环境变量 OCEAN_BIGDATA_JOB_DIR > 默认 data/bigdata_jobs。"""
    return Path(_JOB_DIR_OVERRIDE or os.environ.get("OCEAN_BIGDATA_JOB_DIR") or DEFAULT_JOB_DIR)


def _log_dir():
    """任务日志目录：覆盖值 > 环境变量 OCEAN_BIGDATA_LOG_DIR > 默认 logs/bigdata。"""
    return Path(_LOG_DIR_OVERRIDE or os.environ.get("OCEAN_BIGDATA_LOG_DIR") or DEFAULT_LOG_DIR)


def _engine_root():
    """pipeline_engine 根目录：覆盖值 > 环境变量 OCEAN_PIPELINE_ROOT > engines/hadoop_vm/pipeline_engine。"""
    return Path(_ENGINE_ROOT_OVERRIDE or os.environ.get("OCEAN_PIPELINE_ROOT") or DEFAULT_ENGINE_ROOT)


def _toolbox_dir():
    """engine 下的 toolbox 目录，register_dataset.py / pipeline_runner.py 都住在这。"""
    return _engine_root() / "toolbox"


def configure(job_dir=None, log_dir=None, engine_root=None):
    """测试/部署时改目录。生产不调用，默认落在项目 data/ 与 logs/ 下。"""
    global _JOB_DIR_OVERRIDE, _LOG_DIR_OVERRIDE, _ENGINE_ROOT_OVERRIDE
    with _LOCK:
        _JOB_DIR_OVERRIDE = Path(job_dir) if job_dir else None
        _LOG_DIR_OVERRIDE = Path(log_dir) if log_dir else None
        _ENGINE_ROOT_OVERRIDE = Path(engine_root) if engine_root else None
        _ACTIVE.clear()


def _job_path(job_id):
    """job_id → 对应的任务 JSON 文件路径。"""
    return _job_dir() / (str(job_id) + ".json")


def _atomic_json(path, data):
    """原子写 JSON：先写 .tmp 再 os.replace，进程中途被杀也不会留下半个文件。
    流程：建父目录 → 写临时文件 → 一步 replace。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def _read_job(job_id):
    """按 job_id 读任务记录。
    job_id 先过 JOB_RE 白名单（防路径穿越）；文件不存在或 JSON 损坏都返回 None，不抛异常。
    """
    job_id = str(job_id or "").strip()
    if not JOB_RE.fullmatch(job_id):
        return None
    path = _job_path(job_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_job(job):
    """把整个任务 dict 原子写回它的 JSON 文件。"""
    _atomic_json(_job_path(job["job_id"]), job)


def _update(job_id, **fields):
    """按 job_id 局部更新字段并立刻落盘。
    rows / tables 是「合并」不是覆盖（各层行数可以分批写进来）；其余字段直接赋值。
    持 _LOCK 保证读-改-写过程不被打断。
    """
    with _LOCK:
        job = _read_job(job_id)
        if job is None:
            return None
        for key, value in fields.items():
            if key in ("rows", "tables") and isinstance(value, dict):
                merged = dict(job.get(key) or {})
                merged.update(value)
                job[key] = merged
            else:
                job[key] = value
        job["updated_at"] = _now()
        _write_job(job)
        return job


def _append_log(log_path, text):
    """往日志文件追加一行。目录不存在就建；写失败静默（日志不该反过来让任务失败）。"""
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            if not text.endswith("\n"):
                fh.write("\n")
    except Exception:
        pass


def _validate_dataset_id(dataset_id):
    """dataset_id 白名单校验：小写字母开头、a-z0-9_、≤32 字符，且不能是保留字 all。"""
    value = str(dataset_id or "").strip()
    if not DATASET_RE.fullmatch(value) or value == "all":
        raise ValueError("dataset_id 只允许小写字母开头、a-z0-9_，最长 32 字符，且不能是 all: %r"
                         % dataset_id)
    return value


def dataset_id_for_file(file_id):
    """file_id -> 稳定的 dataset_id。同一个文件重复提交时不会长出新数据集。"""
    fid = str(file_id or "").strip()
    if not re.fullmatch(r"[0-9A-Za-z_]{1,24}", fid):
        raise ValueError("file_id 格式不对：%r。用文件卡上那串，不是文件名。" % file_id)
    return _validate_dataset_id("upload_" + fid.lower())


def _age_seconds(job):
    """距 updated_at 过了多少秒；时间戳坏了返回 999999（会被当成僵尸任务处理）。"""
    try:
        stamp = datetime.strptime(job.get("updated_at") or "", "%Y-%m-%d %H:%M:%S")
        return max((datetime.now() - stamp).total_seconds(), 0.0)
    except Exception:
        return 999999.0


def should_auto_start(card):
    """上传后是否值得自动入仓。返回 (ok, reason)。"""
    if not isinstance(card, dict):
        return False, "not_card"
    if card.get("kind") != "table":
        return False, "not_table"
    if card.get("landing_error"):
        return False, "landing_error"
    landing = card.get("landing") or {}
    files = landing.get("files") or []
    if len(files) != 1:
        return False, "multi_sheet" if len(files) > 1 else "no_csv"
    raw_csv = str(files[0].get("csv") or "").strip()
    if not raw_csv:
        return False, "no_csv"
    base = Path(str(landing.get("dir") or ""))
    csv_path = base / raw_csv
    if not base.is_dir() or not csv_path.is_file() or csv_path.stat().st_size <= 0:
        return False, "csv_missing"
    return True, ""


def _validate_card(card, card_path):
    """校验这张卡能不能进四层管道，不能就抛统一的中文错误。
    检查点：kind 是 table / 没有 landing_error / 只有 1 个 CSV / CSV 真实存在且非空 / card.json 在磁盘上。
    """
    ok, reason = should_auto_start(card)
    if not ok:
        if reason == "not_table":
            raise ValueError("只有表格类文件能进四层管道；这个文件的 kind=%r。" % card.get("kind"))
        if reason == "landing_error":
            raise ValueError("这个文件还没有成功转成标准 CSV：%s" % card.get("landing_error"))
        if reason == "multi_sheet":
            raise ValueError("当前骨架一次只接收一个 CSV/工作表；这个文件有 %d 个，"
                             "请分别上传或先拆表。" % len((card.get("landing") or {}).get("files") or []))
        if reason == "csv_missing":
            raise ValueError("标准 CSV 不存在或为空，不能注册数据集。")
        raise ValueError("这个文件不能注册成数据集（reason=%s）。" % reason)
    if not Path(card_path).is_file():
        raise ValueError("上传卡片不存在：%s" % card_path)


def _card_for_file(file_id):
    """file_id → (card, card_path)。
    流程：从 upload_store 找到卡片 → 定位同目录的 card.json → 跑 _validate_card → 返回。
    """
    try:
        from core import upload_store
        card = upload_store.find_card(str(file_id or "").strip())
    except Exception:
        card = None
    if not card:
        raise ValueError("没有这个 file_id：%s。只能处理这次会话里上传过的文件，"
                         "id 用文件卡上的那串。" % file_id)
    card_path = Path(str(card.get("path") or "")).parent / "card.json"
    if not card_path.is_file():
        raise ValueError("文件卡缺少 card.json：%s" % card_path)
    _validate_card(card, card_path)
    return card, card_path


def _resolve_job(job_id="", file_id="", dataset_id=""):
    """按 job_id / file_id / dataset_id 任一条件找到任务记录。
    优先级 job_id > file_id > dataset_id；找到后都先过 _reap_stale 清掉僵尸任务。
    """
    job_id = str(job_id or "").strip()
    if job_id:
        job = _read_job(job_id)
        if not job:
            raise ValueError("没有这个 job_id：%s。" % job_id)
        return _reap_stale(job)
    file_id = str(file_id or "").strip()
    if file_id:
        job = find_job_by_file(file_id)
        if not job:
            raise ValueError("文件 %s 还没有大数据任务。先让 bigdata_process 处理它。" % file_id)
        return _reap_stale(job)
    dataset_id = str(dataset_id or "").strip()
    if dataset_id:
        _validate_dataset_id(dataset_id)
        job = find_job_by_dataset(dataset_id)
        if not job:
            raise ValueError("数据集 %s 没有可查的任务记录。" % dataset_id)
        return _reap_stale(job)
    raise ValueError("要查任务，至少给 job_id / file_id / dataset_id 中的一个。")


def find_job_by_file(file_id):
    """按 file_id 找最新一条任务（排序逻辑在 _find_latest）。"""
    fid = str(file_id or "").strip()
    if not fid:
        return None
    return _find_latest(lambda job: job.get("file_id") == fid)


def find_job_by_dataset(dataset_id):
    """按 dataset_id 找最新一条任务。"""
    ds = str(dataset_id or "").strip()
    if not ds:
        return None
    return _find_latest(lambda job: job.get("dataset_id") == ds)


def _find_latest(predicate):
    """扫所有 bg_*.json，返回满足 predicate 的最新一条。
    排序键用 (updated_at, created_at, created_ts, 文件 mtime) 四元组 ——
    同一秒创建的任务也能分出先后，避免「失败重试后仍拿到旧任务」。
    """
    latest = None
    latest_key = None
    try:
        paths = list(_job_dir().glob("bg_*.json"))
    except Exception:
        return None
    for path in paths:
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not predicate(job):
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        # 同一秒内创建/更新的任务靠 created_at + 文件 mtime 分出先后，
        # 否则“失败任务重试后”find_job_by_file 可能仍拿到旧任务。
        key = (str(job.get("updated_at") or ""), str(job.get("created_at") or ""),
               float(job.get("created_ts") or 0), mtime)
        if latest is None or key > latest_key:
            latest = job
            latest_key = key
    return latest


def _queued_jobs():
    """按创建时间排队的等待任务。只读 job 文件，不碰 _ACTIVE。"""
    items = []
    try:
        paths = list(_job_dir().glob("bg_*.json"))
    except Exception:
        return items
    for path in paths:
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if job.get("status") == "queued":
            items.append(job)
    items.sort(key=lambda j: (str(j.get("created_at") or ""),
                              float(j.get("created_ts") or 0),
                              str(j.get("job_id") or "")))
    return items


def _queue_message(job_id):
    """算这个排队任务前面还有几个：队列里的位置 + 是否有任务正占着执行槽。"""
    items = _queued_jobs()
    ids = [j.get("job_id") for j in items]
    position = ids.index(job_id) + 1 if job_id in ids else 0
    ahead = max(position - 1, 0) + (1 if _PIPELINE_SLOT.locked() else 0)
    if ahead > 0:
        return "排队中，前面还有 %d 个任务" % ahead
    return "排队中，马上开始"


def _refresh_queue_messages():
    """更新所有等待任务的“前面还有几个”。失败不影响主流程。"""
    for job in _queued_jobs():
        try:
            _update(job["job_id"], message=_queue_message(job["job_id"]))
        except Exception:
            pass


def _reap_stale(job):
    """服务重启后，磁盘里会留下“执行中”的幽灵任务。这里把它标成失败。"""
    if job.get("status") not in RUNNING:
        return job
    job_id = job.get("job_id")
    thread = _ACTIVE.get(job_id)
    if thread is not None and thread.is_alive():
        return job
    if job.get("pid") == os.getpid() and _age_seconds(job) < 15:
        return job
    reason = "服务重启或后台线程已退出，任务中断；请重新提交这个文件。"
    if job.get("pid") != os.getpid():
        reason = "服务重启后找不到原来的后台线程，任务中断；请重新提交这个文件。"
    return _update(job_id, status="failed", stage="failed", finished_at=_now(),
                   message=reason, error=reason) or job


def start_for_card(card_path, file_id, dataset_id="", display_name="", force=False, run_async=True):
    """幂等地创建一个后台任务。返回任务记录（不会等四层跑完）。"""
    force = _as_bool(force)
    card_path = Path(card_path)
    try:
        card = json.loads(card_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError("读取上传卡片失败：%s" % exc)
    _validate_card(card, card_path)

    fid = str(file_id or card.get("file_id") or "").strip()
    if not fid:
        raise ValueError("缺少 file_id，无法创建大数据任务。")
    ds = _validate_dataset_id(dataset_id or dataset_id_for_file(fid))
    name = str(display_name or card.get("name") or ds)[:120]

    with _LOCK:
        existing = _find_latest(lambda job: job.get("file_id") == fid and job.get("dataset_id") == ds)
        if existing:
            existing = _reap_stale(existing)
            # 排队/执行中绝不重复起任务；失败或已完成时，只有显式 force 才开新任务。
            if existing.get("status") in RUNNING or not force:
                return existing
        job_id = "bg_" + uuid.uuid4().hex[:12]
        log_path = _log_dir() / (job_id + ".log")
        job = {
            "job_id": job_id,
            "dataset_id": ds,
            "file_id": fid,
            "name": name,
            "card_path": str(card_path),
            "status": "queued",
            "stage": "queued",
            "stage_index": 0,
            "stage_total": 4,
            "message": "已排队，等待上传 HDFS 与注册数据集",
            "created_at": _now(),
            "created_ts": time.time(),
            "updated_at": _now(),
            "started_at": "",
            "finished_at": "",
            "pid": os.getpid(),
            "error": "",
            "log_path": str(log_path),
            "rows": {},
            "tables": {},
            "ads_summary": None,
            "ads_result": None,
            "result_error": "",
        }
        _write_job(job)

    if run_async:
        _launch_worker(job_id, bool(force))
    else:
        _worker(job_id, bool(force))
    result = _read_job(job_id) or job
    result["_created_new"] = True
    return result


def _launch_worker(job_id, force):
    """起一个 daemon 线程跑 _worker，并登记到 _ACTIVE。
    登记是为了让 _reap_stale 能判断「线程还活着」，避免把在跑的任务误判成僵尸。
    """
    thread = threading.Thread(target=_worker, args=(job_id, force),
                              name="bigdata-" + job_id, daemon=True)
    _ACTIVE[job_id] = thread
    thread.start()


def _worker(job_id, force=False):
    # 先排队，再抢执行槽；等待期间状态保持 queued，前端能看到“前面还有几个”。
    """一个任务的主流程：抢执行槽 → 注册数据集 → 跑四层 → 查 ADS 摘要 → 置 done。
    流程：
     1) 刷新队列提示，阻塞式拿 _PIPELINE_SLOT（同时只跑一个管道，保护 3.7GB 虚拟机）
     2) 置 registering，subprocess 调 register_dataset.py 把 CSV 传到 HDFS
     3) 读 dataset spec 拿到各层表名，置 registered
     4) subprocess 调 pipeline_runner.py 跑四层，逐行解析日志推进进度
     5) 查一次 ADS 摘要写进 job（失败只记 result_error，不算任务失败）
     6) 置 done；任何异常 → 置 failed，并附最近 25 行日志
     7) finally 释放执行槽、注销线程、刷新队列
    """
    _refresh_queue_messages()
    _PIPELINE_SLOT.acquire()
    try:
        job = _read_job(job_id)
        if job is None:
            return
        _update(job_id, status="registering", stage="registering", started_at=_now(),
                stage_index=0, message="正在上传标准 CSV 到 HDFS 并注册数据集")

        env = _subprocess_env()
        register_cmd = [
            sys.executable, str(_toolbox_dir() / "register_dataset.py"),
            "--card", job["card_path"],
            "--dataset-id", job["dataset_id"],
            "--root", str(_engine_root()),
        ]
        if job.get("name"):
            register_cmd += ["--name", job["name"]]
        if force:
            register_cmd.append("--force")
        _run_stage(job_id, register_cmd, "registering", "上传 HDFS + 注册数据集", env)

        spec = _load_spec(job["dataset_id"])
        tables = _table_names(spec)
        _update(job_id, status="registered", stage="registered", stage_index=0,
                message="数据集已注册，开始执行四层", tables=tables,
                rows={}, hdfs_file=str((spec.get("upload") or {}).get("hdfs_file") or ""))

        pipeline_cmd = [
            sys.executable, str(_toolbox_dir() / "pipeline_runner.py"),
            "--root", str(_engine_root()),
            "--dataset", job["dataset_id"],
            "--executor", "ssh",
        ]
        _run_stage(job_id, pipeline_cmd, "registered", "执行 ODS -> DWD -> DWS -> ADS", env)

        try:
            bundle = _query_ads_bundle(job["dataset_id"])
            _update(job_id, ads_summary=bundle["summary"], ads_result=bundle,
                    result_error="")
        except Exception as exc:
            _update(job_id, result_error=str(exc))
            _append_log(job["log_path"], "[warn] ADS 摘要查询失败：%s" % exc)
        _update(job_id, status="done", stage="done", stage_index=4,
                message="四层处理完成", finished_at=_now())
    except Exception as exc:
        job = _read_job(job_id) or {}
        tail = _tail_log(job.get("log_path"), 25)
        message = str(exc).strip() or exc.__class__.__name__
        full = message if not tail else message + "\n最近日志：\n" + tail
        _update(job_id, status="failed", stage="failed", finished_at=_now(),
                message="处理失败", error=full[:8000])
        _append_log(job.get("log_path"), "[failed] %s" % full)
    finally:
        _PIPELINE_SLOT.release()
        _ACTIVE.pop(job_id, None)
        _refresh_queue_messages()


def _run_stage(job_id, cmd, stage, title, env):
    """跑一个子进程，并把输出实时接进任务状态。
    流程：先往日志写分隔头 → Popen（stderr 并入 stdout、UTF-8、行缓冲）→
    逐行 append 日志 + 存最后 50 行 tail + 交 _ingest_line 解析进度 →
    退出码非 0 就用 tail 拼成错误信息抛出。
    """
    job = _read_job(job_id) or {}
    log_path = job.get("log_path") or str(_log_dir() / (job_id + ".log"))
    _append_log(log_path, "\n===== %s =====\n$ %s\n" % (title, " ".join(cmd)))
    tail = deque(maxlen=50)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(_toolbox_dir()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
    except OSError as exc:
        raise RuntimeError("启动%s失败：%s" % (title, exc))
    try:
        for line in proc.stdout:
            _append_log(log_path, line.rstrip("\r\n"))
            tail.append(line.rstrip("\r\n"))
            _ingest_line(job_id, line.rstrip("\r\n"))
        code = proc.wait()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if code != 0:
        detail = "\n".join(tail)
        raise RuntimeError("%s失败（退出码 %d）\n最近日志：\n%s" % (title, code, detail))
    return code


def _ingest_line(job_id, line):
    """解析 pipeline 输出的一行，把状态/阶段推进到 job。
    识别的标记：
     [upload] / [register]        → registering
     [plan] / [vars] / [executor] → registered
     [run] .../ods.sql            → 正在跑哪一层，stage_index 1~4
     [verify] rows=N              → 记该层行数
     [all-done]                   → 四层完成，进入收尾
    """
    text = str(line or "").strip()
    if not text:
        return
    if text.startswith("[upload]") or text.startswith("[register]"):
        _update(job_id, status="registering", stage="registering", message=text[:300])
        return
    if text.startswith("[plan]") or text.startswith("[vars]") or text.startswith("[executor]"):
        _update(job_id, status="registered", stage="registered", message=text[:300])
        return
    if text.startswith("[run]"):
        m = re.search(r"/\s*([a-z]+)\.", text)
        layer = m.group(1) if m else ""
        if layer in LAYERS:
            index = LAYERS.index(layer) + 1
            _update(job_id, status=layer, stage=layer, stage_index=index,
                    message="正在执行 %s 层" % layer.upper())
        return
    if text.startswith("[verify]"):
        m = re.search(r"/\s*([a-z]+)\.", text)
        layer = m.group(1) if m else ""
        n = re.search(r"rows=(\d+)", text)
        fields = {"message": text[:300]}
        if layer in LAYERS and n:
            fields["rows"] = {layer: int(n.group(1))}
        _update(job_id, **fields)
        return
    if text.startswith("[all-done]"):
        _update(job_id, stage="ads", message="四层节点全部完成，正在收尾")
        return


def _subprocess_env():
    """给子进程准备环境：本机 env + VM 连接信息 + 固定 UTF-8 + pipeline 的默认开关。"""
    env = os.environ.copy()
    _ensure_vm_env(env)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PIPELINE_EXECUTOR", "ssh")
    env["PIPELINE_STREAM_HIVE"] = "0"
    env.setdefault("REMOTE_HIVE_BIN", "/app/hive/bin/hive")
    env.setdefault("REMOTE_HDFS_BIN", "/app/hadoop/bin/hdfs")
    env.setdefault("REMOTE_UPLOAD_DIR", "/tmp/pipeline_engine_upload")
    env.setdefault("DATASET_HDFS_ROOT", "/hdfs/ocean/datasets")
    return env


def _ensure_vm_env(target=None):
    """补齐 VM_HOST/PORT/USER/PASSWORD：优先读 engines.hadoop_vm.config，读不到退回环境变量或默认值。"""
    target = target if target is not None else os.environ
    if target.get("VM_HOST"):
        return target
    try:
        from engines.hadoop_vm import config as vm
        target["VM_HOST"] = str(vm.HOST)
        target["VM_PORT"] = str(vm.PORT)
        target["VM_USER"] = str(vm.USER)
        target["VM_PASSWORD"] = str(vm.PASSWORD)
    except Exception:
        target.setdefault("VM_HOST", os.environ.get("OCEAN_VM_HOST", "192.168.233.131"))
        target.setdefault("VM_PORT", os.environ.get("OCEAN_VM_PORT", "22"))
        target.setdefault("VM_USER", os.environ.get("OCEAN_VM_USER", "root"))
        target.setdefault("VM_PASSWORD", os.environ.get("OCEAN_VM_PASSWORD", ""))
    return target


def _tail_log(path, lines=30):
    """读日志文件最后 N 行；文件不存在或读失败返回空串。"""
    try:
        if not path or not Path(path).is_file():
            return ""
        data = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(data[-lines:])
    except Exception:
        return ""


def _ensure_toolbox_path():
    """把 toolbox 目录塞进 sys.path，好 import pipeline_lib / pipeline_runner。"""
    toolbox = str(_toolbox_dir())
    if toolbox not in sys.path:
        sys.path.insert(0, toolbox)


def _load_spec(dataset_id):
    """读数据集注册后生成的 dataset.json；读不到就抛「这个数据集还没注册成功」。"""
    _ensure_toolbox_path()
    import pipeline_lib
    try:
        return pipeline_lib.load_dataset_spec(dataset_id, _engine_root())
    except Exception as exc:
        raise ValueError("数据集 %s 还没有注册成功：%s" % (dataset_id, exc))


def _table_names(spec):
    """从 spec 里取各层表名（ODS/DWD/DWS/ADS 以及 ads_quality / ads_top）。"""
    _ensure_toolbox_path()
    from pipeline_lib import table_names
    return table_names(spec)


def _hive_query(sql):
    """执行一条 Hive SQL 并返回 stdout。
    _HIVE_LOCK 保证同一时刻只有一个 Hive 进程（Hive CLI 启动成本高，并发还会抢 metastore）。
    """
    _ensure_vm_env()
    _ensure_toolbox_path()
    import pipeline_runner as runner
    with _HIVE_LOCK:
        code, output = runner._remote_exec(runner._remote_hive_parts() + ["-S", "-e", sql])
    if code != 0:
        raise RuntimeError("Hive 查询失败（退出码 %d）：%s" % (code, output[-1200:]))
    return output


def _db_name(layer):
    """取某层的库名（ODS_DB 等环境变量），并过 DB_RE 白名单校验，防 SQL 注入。"""
    value = str(os.environ.get(layer.upper() + "_DB", layer + "_lake")).strip()
    if not DB_RE.fullmatch(value):
        raise ValueError("%s_DB 不是合法 Hive 库名：%r" % (layer.upper(), value))
    return value


def _tab_rows(output, ncols):
    """把 Hive 的 tab 分隔输出解析成二维数组，顺手过滤 WARN/SLF4J 这类噪音行。"""
    rows = []
    for line in str(output or "").splitlines():
        text = line.rstrip("\r")
        if not text or text.startswith(("WARN", "SLF4J", "log4j", "Exception", "OK", "Time taken")):
            continue
        parts = text.split("\t")
        if len(parts) == ncols:
            rows.append(parts)
    return rows


def _to_int(value):
    """容错转 int：先转 float 再转 int，失败返回 None。"""
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def _to_float(value):
    """容错转 float，失败返回 None。"""
    try:
        return float(str(value).strip())
    except Exception:
        return None


def _as_bool(value):
    """模型可能把 retry 写成 "false" 字符串；bool("false") 是 True，必须单独解析。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in ("1", "true", "yes", "y", "是", "重试")


def _query_ads_bundle(dataset_id):
    """一次 Hive 启动取回摘要 / 列质量 / Top 值。

    为什么不是三个函数各查一次：Hive CLI 的启动成本远大于 SQL 本身，
    实测同一个数据集三次查询约 2.5 分钟，合成一次后只剩一次启动。
    dataset_id 仍然只来自 DATASET_RE，表名来自 dataset.json，模型插不进 SQL。
    """
    spec = _load_spec(dataset_id)
    names = _table_names(spec)
    ads_db = _db_name("ads")
    summary_marker = "__BD_SUMMARY__"
    quality_marker = "__BD_QUALITY__"
    top_marker = "__BD_TOP__"
    sql = (
        "SELECT '%s';\n"
        "SELECT row_count, column_count, total_cells, non_blank_cells, blank_rate, "
        "columns_with_cast_failures, columns_with_high_blank_rate, measured_at "
        "FROM %s.%s WHERE dataset_id = '%s' LIMIT 1;\n"
        "SELECT '%s';\n"
        "SELECT column_rank, column_name, source_type, total_rows, blank_rate, "
        "distinct_values, numeric_min, numeric_max, numeric_avg, cast_failed_rows "
        "FROM %s.%s ORDER BY column_rank LIMIT 10;\n"
        "SELECT '%s';\n"
        "SELECT column_name, value, value_count, value_rank "
        "FROM %s.%s ORDER BY column_name, value_rank LIMIT 40;"
        % (summary_marker, ads_db, names["ads"], dataset_id,
           quality_marker, ads_db, names["ads_quality"],
           top_marker, ads_db, names["ads_top"])
    )
    output = _hive_query(sql)
    sections = {"summary": [], "quality": [], "top": []}
    expected = {"summary": 8, "quality": 10, "top": 4}
    current = None
    for line in str(output or "").splitlines():
        text = line.rstrip("\r")
        if text.strip() == summary_marker:
            current = "summary"
            continue
        if text.strip() == quality_marker:
            current = "quality"
            continue
        if text.strip() == top_marker:
            current = "top"
            continue
        if not current or not text.strip():
            continue
        if text.startswith(("WARN", "SLF4J", "log4j", "Exception", "OK", "Time taken")):
            continue
        parts = text.split("\t")
        if len(parts) == expected[current]:
            sections[current].append(parts)
    if not sections["summary"]:
        raise RuntimeError("ADS 摘要表没有返回数据：%s.%s" % (ads_db, names["ads"]))
    row = sections["summary"][-1]
    summary = {
        "row_count": _to_int(row[0]),
        "column_count": _to_int(row[1]),
        "total_cells": _to_int(row[2]),
        "non_blank_cells": _to_int(row[3]),
        "blank_rate": _to_float(row[4]),
        "columns_with_cast_failures": _to_int(row[5]),
        "columns_with_high_blank_rate": _to_int(row[6]),
        "measured_at": row[7],
    }
    return {"dataset_id": dataset_id, "summary": summary,
            "quality": sections["quality"], "top": sections["top"]}


def _fmt_num(value, digits=4):
    """数字格式化：None → '-'；float 用 %g 留有效位；其余 str()。"""
    if value is None:
        return "-"
    if isinstance(value, float):
        return ("%." + str(digits) + "g") % value
    return str(value)


def _fmt_rate(value):
    """比率 → 百分比文本（0.1234 → '12.34%'）；None → '-'。"""
    if value is None:
        return "-"
    return "%.2f%%" % (float(value) * 100.0)


def render_status(job):
    """把任务记录渲染成给人看的状态文本：任务号、状态、进度、各层行数、ADS 摘要、错误、日志路径。"""
    job = _reap_stale(job)
    status = job.get("status") or "unknown"
    lines = [
        "大数据任务：%s" % job.get("job_id", "?"),
        "数据集：%s" % job.get("dataset_id", "?"),
        "文件：%s" % job.get("name", "?"),
        "状态：%s（%s）" % (STATUS_LABEL.get(status, status), STAGE_LABEL.get(job.get("stage"), job.get("stage") or "?")),
    ]
    if job.get("stage") in ("ods", "dwd", "dws", "ads"):
        lines.append("进度：%d/4" % int(job.get("stage_index") or 0))
    rows = job.get("rows") or {}
    if rows:
        lines.append("各层行数：" + "，".join("%s=%s" % (k.upper(), rows[k]) for k in LAYERS if k in rows))
    if job.get("hdfs_file"):
        lines.append("HDFS：%s" % job["hdfs_file"])
    if job.get("ads_summary"):
        s = job["ads_summary"]
        lines.append("ADS 摘要：%s 行 × %s 列；空值率 %s；类型转换失败列 %s；高空值率列 %s"
                     % (_fmt_num(s.get("row_count")), _fmt_num(s.get("column_count")),
                        _fmt_rate(s.get("blank_rate")), _fmt_num(s.get("columns_with_cast_failures")),
                        _fmt_num(s.get("columns_with_high_blank_rate"))))
    if job.get("result_error"):
        lines.append("注意：ADS 摘要查询失败：%s" % job["result_error"])
    if status == "queued" and job.get("message"):
        lines.append("排队信息：%s" % job["message"])
    if status == "failed":
        lines.append("错误：%s" % (job.get("error") or job.get("message") or "未知错误"))
    elif status != "done":
        lines.append("任务在后台运行。稍后再问“跑完了吗”，不要重复提交同一个文件。")
    lines.append("日志：%s" % job.get("log_path", ""))
    return "\n".join(lines)


def process_upload(file_id, dataset_id="", display_name="", retry=False):
    """工具入口：提交一个已上传文件。立即返回，不阻塞四层执行。"""
    retry = _as_bool(retry)
    try:
        card, card_path = _card_for_file(file_id)
        job = start_for_card(card_path, file_id, dataset_id=dataset_id,
                             display_name=display_name or card.get("name"),
                             force=retry)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("提交大数据任务失败：%s" % exc)
    if retry and not job.get("_created_new") and job.get("status") in RUNNING:
        head = "这个文件已经有任务在排队或执行，没有重复提交。\n"
    elif retry:
        head = "已提交大数据重试任务（后台运行，不会阻塞对话）。\n"
    elif job.get("status") == "failed":
        head = "这个文件上次处理失败了；要重试请明确说“重试”。\n"
    else:
        head = "已提交大数据处理任务（后台运行，不会阻塞对话）。\n"
    return (
        head +
        "job_id：%s\n"
        "dataset_id：%s\n"
        "状态：%s\n"
        "处理链路：ODS 原始表 -> DWD 标准化长表 -> DWS 列画像 -> ADS 指标汇总\n"
        "下一步：稍后问“这个任务跑完了吗”，或调用 bigdata_status；完成后状态里会带 ADS 摘要。\n"
        "日志：%s"
        % (job["job_id"], job["dataset_id"], STATUS_LABEL.get(job.get("status"), job.get("status")),
           job.get("log_path", ""))
    )


def job_status(job_id="", file_id="", dataset_id=""):
    """工具入口：查任务进度。job_id / file_id / dataset_id 任选一个。"""
    try:
        job = _resolve_job(job_id=job_id, file_id=file_id, dataset_id=dataset_id)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("查询任务状态失败：%s" % exc)
    return render_status(job)


def _ads_bundle_for(dataset_id, job=None):
    """取 ADS 结果 bundle：job 里有缓存就直接用，否则查一次并回写缓存。"""
    cached = (job or {}).get("ads_result")
    if isinstance(cached, dict) and cached.get("summary"):
        return cached
    bundle = _query_ads_bundle(dataset_id)
    if job and job.get("job_id"):
        try:
            _update(job["job_id"], ads_summary=bundle["summary"], ads_result=bundle,
                    result_error="")
        except Exception:
            pass
    return bundle


def dataset_payload(dataset_id):
    """给前端/工具用的结构化结果：摘要、列质量、Top 值。"""
    ds = _validate_dataset_id(dataset_id)
    job = find_job_by_dataset(ds)
    if job:
        job = _reap_stale(job)
        status = job.get("status")
        if status in RUNNING:
            raise ValueError("数据集 %s 还在处理中（%s），先问 bigdata_status，别急着查结果。"
                             % (ds, STATUS_LABEL.get(status, status)))
        if status == "failed":
            raise ValueError("数据集 %s 处理失败：%s" % (ds, job.get("error") or "未知错误"))
    try:
        return _ads_bundle_for(ds, job)
    except Exception as exc:
        raise ValueError("读取数据集 %s 的 ADS 结果失败：%s" % (ds, exc))


def _clip_lines(lines, limit=900):
    """把多行文本压到 limit 字符内，按整行裁，不切半句。"""
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    out, used = [], 0
    for line in lines:
        if used + len(line) + 1 > limit - 30:
            break
        out.append(line)
        used += len(line) + 1
    out.append("…（已截断；可传 section=quality / top / column=<列名> 查更细）")
    text = "\n".join(out)
    return text[:limit]


def _summary_line(bundle, ds):
    """把 bundle 里的 summary 渲染成一行摘要文本。"""
    s = bundle["summary"]
    return ("数据集 %s：%s 行 × %s 列；总单元格 %s，非空 %s，空值率 %s；"
            "类型转换失败列 %s，高空值率列 %s；测量时间 %s"
            % (ds, _fmt_num(s.get("row_count")), _fmt_num(s.get("column_count")),
               _fmt_num(s.get("total_cells")), _fmt_num(s.get("non_blank_cells")),
               _fmt_rate(s.get("blank_rate")),
               _fmt_num(s.get("columns_with_cast_failures")),
               _fmt_num(s.get("columns_with_high_blank_rate")),
               s.get("measured_at") or "-"))


def _quality_rows(quality):
    """把 ADS 列质量行渲染成 (原始行, 一行文本)。"""
    for row in quality:
        rank, name, source_type, total_rows, blank_rate, distinct, vmin, vmax, vavg, failed = row
        yield row, ("%s. %s [%s] 空值率 %s，去重 %s，min=%s，max=%s，avg=%s，转换失败=%s"
                    % (rank, name, source_type, _fmt_rate(_to_float(blank_rate)), distinct,
                       _fmt_num(_to_float(vmin)), _fmt_num(_to_float(vmax)),
                       _fmt_num(_to_float(vavg)), failed))


def _render_digest(bundle, ds):
    """给模型的紧凑摘要：只留异常列 + 前 3 列画像 + 每列 Top3，控制在 900 字内。"""
    quality = bundle.get("quality") or []
    top = bundle.get("top") or []
    lines = [_summary_line(bundle, ds)]

    bad = []
    for row, _ in _quality_rows(quality):
        rate = _to_float(row[4]) or 0.0
        failed = _to_int(row[9]) or 0
        if rate >= 0.2 or failed > 0:
            bad.append((rate, failed, row[1]))
    if bad:
        bad.sort(reverse=True)
        lines.append("需要关注：" + "；".join(
            "%s 空值率 %.1f%%%s" % (name, rate * 100.0,
                                    "、转换失败 %d 行" % failed if failed else "")
            for rate, failed, name in bad[:5]))
    else:
        lines.append("需要关注：无（没有高空值率或类型转换失败的列）")

    cols = quality[:3]
    if cols:
        lines.append("列画像（空值率前 %d）：" % len(cols))
        for _, text in _quality_rows(cols):
            lines.append("  " + text)

    by_col = {}
    for column, value, count, rank in top:
        by_col.setdefault(column, []).append((value, count))
    picks = []
    for row, _ in _quality_rows(cols):
        column = row[1]
        items = by_col.get(column) or []
        if items:
            picks.append("%s=%s" % (column, "、".join(
                "%s(%s)" % (value, count) for value, count in items[:3])))
    if picks:
        lines.append("Top 值（每列前 3）：" + "；".join(picks))

    lines.append("更细的结果：section=quality（列质量前 10）/ top（每列 Top 值）/ column=<列名>（单列统计+Top 值）")
    return _clip_lines(lines, 900)


def _render_full(bundle, ds):
    """兼容旧调用：完整摘要 + 前 10 列质量 + 最多 40 条 Top 值。"""
    summary = bundle["summary"]
    quality = bundle.get("quality") or []
    top = bundle.get("top") or []
    lines = [
        "数据集 %s 的 ADS 结果" % ds,
        "摘要：%s 行 × %s 列；总单元格 %s，非空 %s，空值率 %s；类型转换失败列 %s，高空值率列 %s；测量时间 %s"
        % (_fmt_num(summary.get("row_count")), _fmt_num(summary.get("column_count")),
           _fmt_num(summary.get("total_cells")), _fmt_num(summary.get("non_blank_cells")),
           _fmt_rate(summary.get("blank_rate")),
           _fmt_num(summary.get("columns_with_cast_failures")),
           _fmt_num(summary.get("columns_with_high_blank_rate")),
           summary.get("measured_at") or "-"),
        "列质量（按空值率降序，前 10）：",
    ]
    if not quality:
        lines.append("  （没有列质量数据）")
    for _, text in _quality_rows(quality):
        lines.append("  " + text)
    lines.append("Top 值（每列前几名，最多 40 条）：")
    if not top:
        lines.append("  （没有 Top 值数据）")
    for column, value, count, rank in top:
        lines.append("  %s #%s：%s（%s 次）" % (column, rank, value, count))
    return "\n".join(lines)


def dataset_result(dataset_id, section="digest", column=""):
    """工具入口：按 section 返回 ADS 结果。

    · digest（默认）：900 字内的分析摘要，够模型直接下结论
    · summary / quality / top：分开取，避免一次塞满上下文
    · column=<列名>：单列统计 + 该列 Top 值
    · all：旧的完整文本，仅排障/人工查看用
    """
    bundle = dataset_payload(dataset_id)
    ds = bundle.get("dataset_id") or dataset_id
    sec = str(section or "digest").strip().lower()
    column = str(column or "").strip()

    if sec in ("", "digest"):
        return _render_digest(bundle, ds)
    if sec in ("all", "full"):
        return _render_full(bundle, ds)
    if sec == "summary":
        return _summary_line(bundle, ds)
    if sec == "quality":
        lines = ["数据集 %s 的列质量（按空值率降序，前 10）：" % ds]
        rows = list(_quality_rows(bundle.get("quality") or []))
        lines += ["  " + text for _, text in rows] or ["  （没有列质量数据）"]
        return "\n".join(lines)
    if sec == "top":
        top = bundle.get("top") or []
        lines = ["数据集 %s 的 Top 值（每列前几名，最多 40 条）：" % ds]
        if not top:
            lines.append("  （没有 Top 值数据）")
        for name, value, count, rank in top:
            lines.append("  %s #%s：%s（%s 次）" % (name, rank, value, count))
        return "\n".join(lines)
    if sec == "column":
        if not column:
            raise ValueError("section=column 时必须给 column，列名用文件卡「列：」里的原文")
        quality = bundle.get("quality") or []
        target = None
        for row in quality:
            if str(row[1]) == column:
                target = row
                break
        if target is None:
            names = [str(r[1]) for r in quality]
            raise ValueError("没有这一列：%s。可用列：%s"
                             % (column[:60], "、".join(names[:20]) or "（无）"))
        _, info = next(_quality_rows([target]))
        lines = ["数据集 %s · 列 %s" % (ds, column), info]
        items = [t for t in (bundle.get("top") or []) if str(t[0]) == column]
        if items:
            lines.append("Top 值：")
            for _, value, count, rank in items[:10]:
                lines.append("  #%s %s（%s 次）" % (rank, value, count))
        else:
            lines.append("Top 值：无")
        return "\n".join(lines)
    raise ValueError("section 只能是 digest / summary / quality / top / column / all，收到 %r" % section)



def brief_for_file(file_id):
    """给别的模块用的轻量视图：只给 job_id/dataset_id/status/stage/message。"""
    job = find_job_by_file(file_id)
    if not job:
        return None
    job = _reap_stale(job)
    return {
        "job_id": job.get("job_id"),
        "dataset_id": job.get("dataset_id"),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "message": job.get("message"),
    }


def job_public(job_id="", file_id="", dataset_id=""):
    """返回任务记录的对外白名单字段（去掉内部字段），给前端 / HTTP 层用。"""
    job = _resolve_job(job_id=job_id, file_id=file_id, dataset_id=dataset_id)
    keys = ("job_id", "dataset_id", "file_id", "name", "status", "stage", "stage_index",
            "stage_total", "message", "created_at", "updated_at", "started_at", "finished_at",
            "error", "log_path", "rows", "tables", "ads_summary", "ads_result",
            "result_error", "hdfs_file")
    return {k: job.get(k) for k in keys}


__all__ = [
    "configure", "dataset_id_for_file", "should_auto_start", "start_for_card",
    "process_upload", "job_status", "dataset_result", "dataset_payload", "brief_for_file", "job_public",
    "find_job_by_file", "find_job_by_dataset", "render_status",
]
