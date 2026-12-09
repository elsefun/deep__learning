# -*- coding: utf-8 -*-
"""Stage a normalized upload CSV into HDFS and verify what HDFS actually has.

The upload flow deliberately has side effects only here:

    card.json -> landing/data.csv -> SFTP -> hdfs dfs -put -> byte-size check

`prepare_dataset.py` remains a pure generator.  `register_dataset.py` calls
this module first and writes the manifest only after the upload succeeds.
"""
import hashlib
import os
import re
import shlex
from datetime import datetime
from pathlib import Path

import pipeline_runner as _runner
from pipeline_lib import DATASET_RE, PipelineError
from prepare_dataset import load_card

DEFAULT_HDFS_ROOT = "/hdfs/ocean/datasets"
DEFAULT_REMOTE_UPLOAD_DIR = "/tmp/pipeline_engine_upload"
DEFAULT_HDFS_BIN = "/app/hadoop/bin/hdfs"

_HDFS_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")


def _safe_hdfs_path(value, field):
    text = str(value or "").strip()
    if not text.startswith("/") or text.startswith("//"):
        raise PipelineError("%s 必须是以单个 / 开头的 HDFS 绝对路径: %r" % (field, text))
    if not _HDFS_PATH_RE.fullmatch(text):
        raise PipelineError("%s 含不安全字符: %r" % (field, text))
    if any(part in (".", "..") for part in text.split("/")):
        raise PipelineError("%s 不能包含 . 或 .. 路径段: %r" % (field, text))
    return text


def _require_dataset_id(dataset_id):
    value = str(dataset_id or "").strip()
    if not DATASET_RE.fullmatch(value) or value == "all":
        raise PipelineError("dataset_id 只允许小写字母开头、a-z0-9_，最长 32 字符，且不能是 all: %r"
                            % dataset_id)
    return value


def hdfs_location_for(dataset_id, hdfs_root=None):
    """Return the isolated ODS directory for one dataset."""
    dataset_id = _require_dataset_id(dataset_id)
    root = str(hdfs_root or os.environ.get("DATASET_HDFS_ROOT") or DEFAULT_HDFS_ROOT).strip()
    root = _safe_hdfs_path(root, "DATASET_HDFS_ROOT")
    if root == "/":
        raise PipelineError("DATASET_HDFS_ROOT 不能是 HDFS 根目录 /")
    return root.rstrip("/") + "/" + dataset_id + "/ods"


def local_csv_for_card(card_path):
    """Return (card, landing_file, local_csv), rejecting path escapes.

    `card["landing"]["dir"]` is the upload folder written by file_reader.
    `files[0]["csv"]` is relative to that folder; it is never the original
    Excel/Word file and never the user-supplied display filename.
    """
    card, landing_file, _columns, _rows = load_card(card_path)
    landing = card.get("landing") or {}
    raw_dir = str(landing.get("dir") or "").strip()
    if not raw_dir:
        raise PipelineError("上传卡片缺少 landing.dir，无法定位标准 CSV")
    base = Path(raw_dir).expanduser()
    if not base.is_absolute():
        raise PipelineError("上传卡片 landing.dir 必须是绝对路径: %s" % base)
    if not base.is_dir():
        raise PipelineError("上传落地目录不存在: %s" % base)

    raw_csv = str(landing_file.get("csv") or "").strip()
    if not raw_csv:
        raise PipelineError("上传卡片缺少 landing.files[0].csv")
    relative = Path(raw_csv)
    if relative.is_absolute() or ".." in relative.parts:
        raise PipelineError("landing.files[0].csv 必须是 landing.dir 内的相对路径: %r"
                            % raw_csv)

    base_resolved = base.resolve()
    csv_path = (base / relative).resolve()
    try:
        csv_path.relative_to(base_resolved)
    except ValueError:
        raise PipelineError("landing.files[0].csv 逃出了 landing.dir: %r" % raw_csv)
    if not csv_path.is_file():
        raise PipelineError("标准 CSV 不存在: %s" % csv_path)
    if csv_path.stat().st_size <= 0:
        raise PipelineError("标准 CSV 是空文件，拒绝上传: %s" % csv_path)
    return card, landing_file, csv_path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise PipelineError("计算标准 CSV 的 SHA256 失败: %s" % exc)
    return digest.hexdigest()


def _hdfs_parts(hdfs_bin=None):
    raw = str(hdfs_bin or os.environ.get("REMOTE_HDFS_BIN") or DEFAULT_HDFS_BIN).strip()
    parts = shlex.split(raw)
    if not parts:
        raise PipelineError("REMOTE_HDFS_BIN 为空")
    return parts


def _remote_ok(parts, stream=False):
    code, output = _runner._remote_exec(parts, stream=stream)
    if code != 0:
        raise PipelineError("远程命令失败（退出码 %d）: %s\n%s"
                            % (code, " ".join(str(x) for x in parts), output[-1600:]))
    return output


def _remote_code(parts, stream=False):
    return _runner._remote_exec(parts, stream=stream)


def _parse_hdfs_size(output):
    for line in reversed(output.splitlines()):
        text = line.strip()
        if re.fullmatch(r"\d+", text):
            return int(text)
    raise PipelineError("无法从 HDFS stat 输出解析文件大小: %r" % output[-1600:])


def _remote_cleanup(path):
    try:
        _runner._remote_exec(["rm", "-f", path])
    except Exception:
        pass


def upload_csv_to_hdfs(card_path, dataset_id, hdfs_root=None,
                       hdfs_location=None, remote_upload_dir=None,
                       hdfs_bin=None, stream=False, progress=None):
    """Upload the normalized CSV and prove HDFS received the same bytes.

    Returns metadata suitable for logging or writing into dataset.json.
    Raises PipelineError on any failure; callers must not write a manifest
    before this function returns successfully.
    """
    dataset_id = _require_dataset_id(dataset_id)
    card, landing_file, local_csv = local_csv_for_card(card_path)
    if hdfs_location:
        location = _safe_hdfs_path(hdfs_location, "hdfs_location")
    else:
        location = hdfs_location_for(dataset_id, hdfs_root)
    hdfs_file = location.rstrip("/") + "/data.csv"
    local_size = local_csv.stat().st_size
    digest = sha256_file(local_csv)

    remote_root = str(remote_upload_dir or os.environ.get("REMOTE_UPLOAD_DIR")
                      or DEFAULT_REMOTE_UPLOAD_DIR).strip()
    remote_root = _safe_hdfs_path(remote_root, "REMOTE_UPLOAD_DIR")
    remote_dir = remote_root.rstrip("/") + "/" + dataset_id
    remote_tmp = remote_dir + "/data.csv"
    hdfs = _hdfs_parts(hdfs_bin)
    sftp = None
    try:
        print("[upload] dataset=%s local=%s bytes=%d" % (dataset_id, local_csv, local_size))
        _remote_ok(["mkdir", "-p", remote_dir], stream=stream)
        try:
            client = _runner._ssh_client()
            sftp = client.open_sftp()
            sftp.put(str(local_csv), remote_tmp, callback=progress)
            staged_size = sftp.stat(remote_tmp).st_size
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError("SFTP 上传标准 CSV 失败: %s" % exc)
        if staged_size != local_size:
            raise PipelineError("SFTP 临时文件大小不一致：本地 %d，VM %d" % (local_size, staged_size))
        print("[upload] VM 临时文件校验通过: %s (%d bytes)" % (remote_tmp, staged_size))

        _remote_ok(hdfs + ["dfs", "-mkdir", "-p", location], stream=stream)
        _remote_ok(hdfs + ["dfs", "-put", "-f", remote_tmp, hdfs_file], stream=stream)
        code, output = _remote_code(hdfs + ["dfs", "-test", "-e", hdfs_file], stream=stream)
        if code != 0:
            raise PipelineError("HDFS 文件不存在或不可访问: %s\n%s" % (hdfs_file, output[-1600:]))
        stat_output = _remote_ok(hdfs + ["dfs", "-stat", "%b", hdfs_file], stream=False)
        hdfs_size = _parse_hdfs_size(stat_output)
        if hdfs_size != local_size:
            raise PipelineError("HDFS 文件大小不一致：本地 %d，HDFS %d。拒绝注册数据集"
                                % (local_size, hdfs_size))
        print("[upload] HDFS 校验通过: %s (%d bytes)" % (hdfs_file, hdfs_size))
        return {
            "dataset_id": dataset_id,
            "local_csv": str(local_csv),
            "hdfs_location": location,
            "hdfs_file": hdfs_file,
            "bytes": local_size,
            "sha256": digest,
            "source_file": card.get("name") or "",
            "source_file_id": card.get("file_id") or "",
            "source_csv": landing_file.get("csv") or "data.csv",
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    finally:
        if sftp is not None:
            try:
                sftp.close()
            except Exception:
                pass
        _remote_cleanup(remote_tmp)


__all__ = [
    "DEFAULT_HDFS_ROOT", "DEFAULT_HDFS_BIN", "DEFAULT_REMOTE_UPLOAD_DIR",
    "hdfs_location_for", "local_csv_for_card", "sha256_file",
    "upload_csv_to_hdfs",
]
