# -*- coding: utf-8 -*-
"""Upload a landing CSV and register it as a four-layer dataset.

This is the production replacement for the manual SFTP + hdfs dfs -put
sequence used by the initial smoke test.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import prepare_dataset
from hdfs_stage import hdfs_location_for, local_csv_for_card, upload_csv_to_hdfs
from pipeline_lib import DATASET_RE, PipelineError, resolve_root


def _check_not_registered(root, dataset_id, force):
    out_dir = Path(root) / "datasets" / dataset_id
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise PipelineError("数据集 %s 已存在；如需重建请加 --force" % dataset_id)


def _record_upload_metadata(root, dataset_id, metadata):
    """Attach the upload proof to dataset.json without changing pipeline fields."""
    path = Path(root) / "datasets" / dataset_id / "dataset.json"
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
        keys = ("hdfs_file", "bytes", "sha256", "uploaded_at",
                "source_file", "source_file_id", "source_csv")
        spec["upload"] = {k: metadata[k] for k in keys if k in metadata}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8", newline="\n")
        os.replace(str(tmp), str(path))
    except Exception as exc:
        print("[register] WARNING: 上传元数据未能写入 dataset.json: %s" % exc,
              file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="上传标准 CSV 到 HDFS，并注册四层数据集")
    parser.add_argument("--card", required=True, help="file_reader 写出的 card.json")
    parser.add_argument("--dataset-id", required=True, help="小写字母开头，a-z0-9_，最长 32")
    parser.add_argument("--name", default="", help="展示名，默认用上传文件名")
    parser.add_argument("--hdfs-root", default="", help="HDFS 数据集根目录，默认 DATASET_HDFS_ROOT")
    parser.add_argument("--hdfs-location", default="", help="显式指定 ODS HDFS 目录，优先于 --hdfs-root")
    parser.add_argument("--remote-upload-dir", default="", help="VM 临时上传目录")
    parser.add_argument("--hdfs-bin", default="", help="VM 上的 hdfs 可执行文件，默认 REMOTE_HDFS_BIN")
    parser.add_argument("--root", default="", help="引擎根目录，仅测试时使用")
    parser.add_argument("--force", action="store_true", help="覆盖同 dataset_id 的生成文件")
    parser.add_argument("--stream", action="store_true", help="把远程 hdfs 命令输出同步到终端")
    parser.add_argument("--dry-run", action="store_true", help="只校验卡片和目标路径，不上传、不写 manifest")
    args = parser.parse_args(argv)

    root = resolve_root(args.root)
    dataset_id = str(args.dataset_id or "").strip()
    if not DATASET_RE.fullmatch(dataset_id) or dataset_id == "all":
        raise PipelineError("dataset_id 只允许小写字母开头、a-z0-9_，最长 32 字符，且不能是 all: %r"
                            % args.dataset_id)
    _check_not_registered(root, dataset_id, args.force)

    card, landing_file, local_csv = local_csv_for_card(args.card)
    columns = card.get("columns") or []
    rows = int(card.get("rows"))
    if args.hdfs_location:
        hdfs_location = args.hdfs_location.strip()
    else:
        hdfs_location = hdfs_location_for(dataset_id, args.hdfs_root or None)

    # Validate the generated spec before touching HDFS.  This catches duplicate
    # columns, unsupported types and unsafe HDFS paths without leaving a file.
    spec = prepare_dataset.build_spec(
        card, landing_file, columns, rows, dataset_id,
        args.name or card.get("name") or dataset_id, hdfs_location,
    )

    if args.dry_run:
        print("[dry-run] dataset=%s" % dataset_id)
        print("[dry-run] local_csv=%s" % local_csv)
        print("[dry-run] hdfs_file=%s/data.csv" % spec["hdfs_location"])
        return 0

    metadata = upload_csv_to_hdfs(
        args.card, dataset_id,
        hdfs_location=spec["hdfs_location"],
        remote_upload_dir=args.remote_upload_dir or None,
        hdfs_bin=args.hdfs_bin or None,
        stream=args.stream,
    )
    print("[register] 上传成功，开始生成 SQL 与 manifest: %s" % metadata["hdfs_file"])

    prepare_args = [
        "--root", str(root),
        "--card", str(args.card),
        "--dataset-id", dataset_id,
        "--hdfs-location", spec["hdfs_location"],
    ]
    if args.name:
        prepare_args.extend(["--name", args.name])
    if args.force:
        prepare_args.append("--force")
    try:
        code = prepare_dataset.main(prepare_args)
    except Exception:
        print("[register] 上传成功但注册失败；HDFS 文件保留: %s" % metadata["hdfs_file"],
              file=sys.stderr)
        raise
    _record_upload_metadata(root, dataset_id, metadata)
    print("[register] sha256=%s bytes=%d" % (metadata["sha256"], metadata["bytes"]))
    return code


if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = main()
    except PipelineError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        exit_code = 2
    sys.exit(exit_code)
