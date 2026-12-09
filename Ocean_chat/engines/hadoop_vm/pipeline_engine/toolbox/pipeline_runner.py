# -*- coding: utf-8 -*-
"""Dependency-aware runner for the generic four-layer pipeline.

Execution modes:
  local : run Hive on the same machine (for a VM that has Python 3)
  ssh   : run Python on Windows, upload SQL over SFTP, execute Hive remotely
  auto  : ssh when VM_HOST is set, otherwise local
"""
import argparse
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_lib import (
    DATASET_RE, DB_RE, PipelineError, load_dataset_spec, load_manifest,
    resolve_root, resolve_sql_path, scan_sql_vars, select_nodes,
    SQL_VARS, table_names,
)

_SSH_CLIENT = None


def _env_int(name, default):
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise PipelineError("%s 必须是整数，实际 %r" % (name, raw))


def _env_flag(name, default=True):
    raw = str(os.environ.get(name, "1" if default else "0")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _executor_mode(requested):
    mode = str(requested or os.environ.get("PIPELINE_EXECUTOR") or "auto").strip().lower()
    if mode == "auto":
        return "ssh" if os.environ.get("VM_HOST") else "local"
    if mode not in ("local", "ssh"):
        raise PipelineError("executor 只能是 auto/local/ssh，实际 %r" % mode)
    return mode


def _local_hive_parts():
    raw = os.environ.get("HIVE_BIN", "hive").strip()
    parts = shlex.split(raw)
    if not parts:
        raise PipelineError("HIVE_BIN 为空")
    return parts


def _remote_hive_parts():
    raw = os.environ.get("REMOTE_HIVE_BIN", "hive").strip()
    parts = shlex.split(raw)
    if not parts:
        raise PipelineError("REMOTE_HIVE_BIN 为空")
    return parts


def _ssh_client():
    global _SSH_CLIENT
    if _SSH_CLIENT is not None:
        transport = _SSH_CLIENT.get_transport()
        if transport is not None and transport.is_active():
            return _SSH_CLIENT
        try:
            _SSH_CLIENT.close()
        except Exception:
            pass
        _SSH_CLIENT = None

    host = (os.environ.get("VM_HOST") or "").strip()
    if not host:
        raise PipelineError("SSH 模式缺少 VM_HOST")
    user = (os.environ.get("VM_USER") or "root").strip()
    password = os.environ.get("VM_PASSWORD")
    try:
        port = int(os.environ.get("VM_PORT") or 22)
    except ValueError:
        raise PipelineError("VM_PORT 必须是整数")

    try:
        import paramiko
    except Exception as exc:
        raise PipelineError("SSH 模式需要 paramiko: %s" % exc)

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        kwargs = {
            "hostname": host,
            "port": port,
            "username": user,
            "timeout": 15,
            "banner_timeout": 30,
            "auth_timeout": 30,
        }
        if password:
            kwargs["password"] = password
            kwargs["look_for_keys"] = False
            kwargs["allow_agent"] = False
        client.connect(**kwargs)
    except Exception as exc:
        try:
            client.close()
        except Exception:
            pass
        raise PipelineError("SSH 连接 %s@%s:%d 失败: %s" % (user, host, port, exc))
    _SSH_CLIENT = client
    return client


def _ssh_close():
    global _SSH_CLIENT
    if _SSH_CLIENT is not None:
        try:
            _SSH_CLIENT.close()
        except Exception:
            pass
        _SSH_CLIENT = None


def _remote_shell_command(parts):
    return ("source /etc/profile >/dev/null 2>&1; "
            + " ".join(shlex.quote(str(x)) for x in parts))


def _remote_exec(parts, log_path=None, stream=False):
    client = _ssh_client()
    command = _remote_shell_command(parts)
    channel = None
    chunks = []
    log_fh = None

    def emit(piece):
        if not piece:
            return
        chunks.append(piece)
        text_piece = piece.decode("utf-8", "replace")
        if log_fh is not None:
            log_fh.write(text_piece)
            log_fh.flush()
        if stream:
            sys.stdout.write(text_piece)
            sys.stdout.flush()

    try:
        channel = client.get_transport().open_session()
        channel.set_combine_stderr(True)
        channel.exec_command(command)
        channel.settimeout(1.0)
        if log_path is not None:
            log_fh = Path(log_path).open("w", encoding="utf-8", newline="\n")
        while True:
            try:
                piece = channel.recv(65536)
            except socket.timeout:
                if channel.closed:
                    break
                continue
            if not piece:
                break
            emit(piece)
        code = channel.recv_exit_status()
    except Exception as exc:
        raise PipelineError("远程命令失败: %s" % exc)
    finally:
        if log_fh is not None:
            log_fh.close()
        if channel is not None:
            try:
                channel.close()
            except Exception:
                pass
    return code, b"".join(chunks).decode("utf-8", "replace")


def _upload_remote_sql(dataset_id, node, sql_path, hivevars):
    remote_root = (os.environ.get("REMOTE_RUN_DIR") or "/tmp/pipeline_engine_remote").rstrip("/")
    remote_dir = "%s/%s/%s" % (remote_root, hivevars["run_id"], dataset_id)
    code, output = _remote_exec(["mkdir", "-p", remote_dir])
    if code != 0:
        raise PipelineError("远程创建 SQL 目录失败: %s" % output[-1000:])
    remote_path = "%s/%s" % (remote_dir, sql_path.name)
    try:
        sftp = _ssh_client().open_sftp()
        try:
            sftp.put(str(sql_path), remote_path)
        finally:
            sftp.close()
    except Exception as exc:
        raise PipelineError("SFTP 上传 SQL 失败 %s -> %s: %s" % (sql_path, remote_path, exc))
    return remote_path


def _dataset_vars(spec):
    prefix = spec["table_prefix"]
    names = table_names(spec)
    dbs = {}
    for layer in ("ods", "dwd", "dws", "ads"):
        value = os.environ.get(layer.upper() + "_DB", layer + "_lake").strip()
        if not DB_RE.match(value):
            raise PipelineError("%s_DB 不是合法 Hive 库名: %r" % (layer.upper(), value))
        dbs[layer + "_db"] = value
    top_n = _env_int("TOP_N", 10)
    if top_n < 1 or top_n > 1000:
        raise PipelineError("TOP_N 必须在 1..1000，实际 %d" % top_n)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "dataset_id": spec["dataset_id"],
        "dataset_name": spec["display_name"],
        "table_prefix": prefix,
        "run_id": run_id,
        "ods_db": dbs["ods_db"],
        "dwd_db": dbs["dwd_db"],
        "dws_db": dbs["dws_db"],
        "ads_db": dbs["ads_db"],
        "ods_table": names["ods"],
        "dwd_table": names["dwd"],
        "dws_table": names["dws"],
        "ads_table": names["ads"],
        "ads_quality_table": names["ads_quality"],
        "ads_top_table": names["ads_top"],
        "ods_location": spec["hdfs_location"],
        "top_n": str(top_n),
    }


def _check_dataset(root, dataset_id, nodes):
    spec = load_dataset_spec(dataset_id, root)
    for node in nodes:
        path = resolve_sql_path(root, node["sql"])
        if not path.is_file():
            raise PipelineError("节点 %s/%s 的 SQL 不存在: %s" % (dataset_id, node["node_id"], path))
        used, text = scan_sql_vars(path)
        if not text.strip():
            raise PipelineError("节点 SQL 为空: %s" % path)
        unknown = sorted(used - SQL_VARS)
        if unknown:
            raise PipelineError("节点 %s/%s 使用了未定义变量: %s"
                                % (dataset_id, node["node_id"], ", ".join(unknown)))
    return spec


def _hive_args(hivevars, sql_path):
    args = []
    for key in sorted(hivevars):
        args.extend(["--hivevar", "%s=%s" % (key, hivevars[key])])
    args.extend(["-f", str(sql_path)])
    return args


def _log_path(root, dataset_id, node):
    log_dir = Path(os.environ.get("LOG_DIR", str(root / "logs"))) / dataset_id
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return log_dir / ("%s.%s.log" % (node["node_id"], stamp))


def _write_log(log_path, output, stream):
    with log_path.open("w", encoding="utf-8", newline="\n") as log_fh:
        log_fh.write(output)
    if stream and output:
        sys.stdout.write(output)
        if not output.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()


def _run_local_hive_file(dataset_id, node, sql_path, hivevars, log_path):
    cmd = _local_hive_parts() + _hive_args(hivevars, sql_path)
    tail = deque(maxlen=40)
    lines = []
    stream = _env_flag("PIPELINE_STREAM_HIVE", True)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise PipelineError("启动 Hive 失败: %s" % exc)
    try:
        for line in proc.stdout:
            lines.append(line)
            tail.append(line.rstrip("\r\n"))
            if stream:
                sys.stdout.write(line)
                sys.stdout.flush()
        proc.wait()
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise PipelineError("用户中断；保留日志 %s" % log_path)
    output = "".join(lines)
    _write_log(log_path, output, False)
    if proc.returncode != 0:
        detail = "\n".join(list(tail)[-20:])
        raise PipelineError("节点 %s/%s 失败，退出码 %d\n日志: %s\n最近输出:\n%s"
                            % (dataset_id, node["node_id"], proc.returncode, log_path, detail))


def _run_remote_hive_file(dataset_id, node, sql_path, hivevars, log_path):
    remote_sql = _upload_remote_sql(dataset_id, node, sql_path, hivevars)
    cmd = _remote_hive_parts() + _hive_args(hivevars, remote_sql)
    code, output = _remote_exec(cmd, log_path=log_path,
                                stream=_env_flag("PIPELINE_STREAM_HIVE", True))
    if code != 0:
        detail = "\n".join(output.splitlines()[-20:])
        raise PipelineError("远程节点 %s/%s 失败，退出码 %d\n日志: %s\n最近输出:\n%s"
                            % (dataset_id, node["node_id"], code, log_path, detail))


def _run_hive_file(root, dataset_id, node, hivevars, executor):
    sql_path = resolve_sql_path(root, node["sql"])
    log_path = _log_path(root, dataset_id, node)
    print("[run] %s / %s executor=%s -> %s"
          % (dataset_id, node["node_id"], executor, log_path))
    if executor == "ssh":
        _run_remote_hive_file(dataset_id, node, sql_path, hivevars, log_path)
    else:
        _run_local_hive_file(dataset_id, node, sql_path, hivevars, log_path)
    return log_path


def _parse_count(output):
    nums = []
    for line in output.splitlines():
        text = line.strip().replace(",", "")
        if re.fullmatch(r"\d+", text):
            nums.append(int(text))
    return nums[-1] if nums else None


def _count_rows_local(node, hivevars):
    layer = node["layer"]
    db = hivevars[layer + "_db"]
    table = hivevars[layer + "_table"]
    cmd = _local_hive_parts() + ["-S", "-e", "SELECT COUNT(*) AS cnt FROM %s.%s;" % (db, table)]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise PipelineError("执行行数校验失败: %s" % exc)
    combined = proc.stdout or ""
    if proc.returncode != 0:
        raise PipelineError("行数校验命令失败，退出码 %d: %s"
                            % (proc.returncode, combined[-1200:]))
    return combined


def _count_rows_remote(node, hivevars):
    layer = node["layer"]
    db = hivevars[layer + "_db"]
    table = hivevars[layer + "_table"]
    cmd = _remote_hive_parts() + ["-S", "-e", "SELECT COUNT(*) AS cnt FROM %s.%s;" % (db, table)]
    code, output = _remote_exec(cmd)
    if code != 0:
        raise PipelineError("远程行数校验失败，退出码 %d: %s" % (code, output[-1200:]))
    return output


def _count_rows(node, hivevars, executor):
    combined = _count_rows_remote(node, hivevars) if executor == "ssh" else _count_rows_local(node, hivevars)
    count = _parse_count(combined)
    if count is None:
        raise PipelineError("无法从 Hive 输出解析行数: %s" % combined[-1200:])
    return count


def _verify_node(node, hivevars, executor, allow_empty, min_rows):
    if not _env_flag("PIPELINE_VERIFY_ROWS", True):
        return None
    count = _count_rows(node, hivevars, executor)
    threshold = 0 if allow_empty else min_rows
    print("[verify] %s / %s rows=%d" % (hivevars["dataset_id"], node["node_id"], count))
    if count < threshold:
        raise PipelineError("节点 %s/%s 输出 %d 行，低于最低要求 %d；"
                            "不把空结果当成功" % (hivevars["dataset_id"], node["node_id"], count, threshold))
    return count


def _print_plan(dataset_id, nodes):
    print("[plan] dataset=%s nodes=%d" % (dataset_id, len(nodes)))
    for i, node in enumerate(nodes, 1):
        req = ",".join(node["requires"]) or "-"
        print("  %d. %-16s layer=%-3s requires=%-16s sql=%s"
              % (i, node["node_id"], node["layer"], req, node["sql"]))


def _run_dataset(root, dataset_id, nodes, dry_run, allow_empty, executor):
    spec = _check_dataset(root, dataset_id, nodes)
    hivevars = _dataset_vars(spec)
    _print_plan(dataset_id, nodes)
    print("[vars] ods_db=%s dwd_db=%s dws_db=%s ads_db=%s"
          % (hivevars["ods_db"], hivevars["dwd_db"], hivevars["dws_db"], hivevars["ads_db"]))
    print("[vars] ods_location=%s top_n=%s" % (hivevars["ods_location"], hivevars["top_n"]))
    print("[executor] %s" % executor)
    if dry_run:
        print("[dry-run] SQL 和变量已通过检查，未启动 Hive。")
        return 0
    min_rows = _env_int("PIPELINE_MIN_ROWS", 1)
    completed = []
    for node in nodes:
        _run_hive_file(root, dataset_id, node, hivevars, executor)
        _verify_node(node, hivevars, executor, allow_empty, min_rows)
        completed.append(node["node_id"])
    print("[ok] dataset=%s completed=%s" % (dataset_id, ",".join(completed)))
    return 0


def _cmd_list(root):
    manifest = load_manifest(root)
    if not manifest:
        print("(manifest 为空；先运行 prepare_dataset.py 注册数据集)")
        return 0
    for dataset_id in manifest:
        spec = load_dataset_spec(dataset_id, root)
        print("%-32s nodes=%-2d rows=%-10s %s"
              % (dataset_id, len(manifest[dataset_id]), spec["row_count"], spec["display_name"]))
    return 0


def _cmd_validate(root):
    manifest = load_manifest(root)
    if not manifest:
        print("[validate] manifest 为空；骨架结构有效，但尚无已注册数据集。")
        return 0
    print("[validate] engine=%s" % root)
    for dataset_id in manifest:
        nodes = select_nodes(manifest, dataset_id)
        _check_dataset(root, dataset_id, nodes)
        print("[validate] OK %s nodes=%d" % (dataset_id, len(nodes)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="通用 ODS→DWD→DWS→ADS 管道执行器")
    parser.add_argument("--dataset", default="", help="数据集 ID；all 表示全部")
    parser.add_argument("--node", default="", help="只跑一个节点及其依赖，仅用于调试")
    parser.add_argument("--executor", choices=("auto", "local", "ssh"), default="auto",
                        help="auto/local/ssh；auto 在设置 VM_HOST 时使用 ssh")
    parser.add_argument("--dry-run", action="store_true", help="只校验并打印计划，不启动 Hive")
    parser.add_argument("--allow-empty", action="store_true", help="允许输出 0 行，默认不允许")
    parser.add_argument("--list", action="store_true", help="列出已注册数据集")
    parser.add_argument("--validate", action="store_true", help="静态校验 manifest、SQL 和变量")
    parser.add_argument("--root", default="", help="引擎根目录，仅测试时使用")
    args = parser.parse_args(argv)

    root = resolve_root(args.root)
    if args.list:
        return _cmd_list(root)
    if args.validate:
        return _cmd_validate(root)

    executor = _executor_mode(args.executor)
    manifest = load_manifest(root)
    if not args.dataset:
        raise PipelineError("必须指定 --dataset，或使用 --list/--validate")
    if args.dataset == "all":
        if args.node:
            raise PipelineError("--node 不能与 --dataset all 同时使用")
        dataset_ids = list(manifest)
        if not dataset_ids:
            raise PipelineError("manifest 为空，没有可运行的数据集")
    else:
        if not DATASET_RE.match(args.dataset):
            raise PipelineError("非法 dataset_id: %r" % args.dataset)
        dataset_ids = [args.dataset]

    started = time.time()
    for dataset_id in dataset_ids:
        nodes = select_nodes(manifest, dataset_id, args.node or None)
        _run_dataset(root, dataset_id, nodes, args.dry_run, args.allow_empty, executor)
    print("[all-done] datasets=%d elapsed=%.1fs" % (len(dataset_ids), time.time() - started))
    return 0


if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = main()
    except PipelineError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        exit_code = 2
    finally:
        _ssh_close()
    sys.exit(exit_code)
