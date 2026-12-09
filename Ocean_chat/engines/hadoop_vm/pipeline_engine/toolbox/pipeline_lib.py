# -*- coding: utf-8 -*-
"""Shared manifest/spec helpers for the generic four-layer pipeline."""
import json
import os
import re
from pathlib import Path
from pathlib import PurePosixPath

ENGINE_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_NAME = "manifest.tsv"
DATASET_DIR = "datasets"
LAYERS = ("ods", "dwd", "dws", "ads")

DATASET_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
NODE_RE = re.compile(r"^[a-z][a-z0-9_.]{1,63}$")
DB_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
COLUMN_TYPES = {"string", "bigint", "double", "date"}
MAX_COLUMNS = 120

SQL_VAR_RE = re.compile(r"\$\{hivevar:([A-Za-z_][A-Za-z0-9_]*)\}")
SQL_VARS = {
    "dataset_id", "dataset_name", "table_prefix", "run_id",
    "ods_db", "dwd_db", "dws_db", "ads_db",
    "ods_table", "dwd_table", "dws_table", "ads_table",
    "ads_quality_table", "ads_top_table", "ods_location", "top_n",
}


class PipelineError(RuntimeError):
    pass


def resolve_root(root=None):
    return Path(root).resolve() if root else ENGINE_ROOT


def sql_quote(value):
    escaped = str(value).replace("\\", "\\\\").replace("'", "''")
    return "'" + escaped + "'"


def table_names(spec):
    prefix = str(spec.get("table_prefix") or "").strip()
    if not PREFIX_RE.match(prefix):
        raise PipelineError("非法 table_prefix: %r" % prefix)
    return {
        "ods": prefix + "_ods",
        "dwd": prefix + "_dwd_long",
        "dws": prefix + "_dws_profile",
        "ads": prefix + "_ads_summary",
        "ads_quality": prefix + "_ads_column_quality",
        "ads_top": prefix + "_ads_top_values",
    }


def table_for_layer(spec, layer):
    names = table_names(spec)
    if layer not in ("ods", "dwd", "dws", "ads"):
        raise PipelineError("未知层: %s" % layer)
    return names[layer]


def _require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise PipelineError("%s 必须是非空字符串" % field)
    if "\n" in value or "\r" in value or "\t" in value:
        raise PipelineError("%s 不能包含换行或制表符" % field)
    return value.strip()


def validate_dataset_spec(spec, expected_id=None):
    if not isinstance(spec, dict):
        raise PipelineError("dataset.json 顶层必须是对象")
    dataset_id = _require_text(spec.get("dataset_id"), "dataset_id")
    if not DATASET_RE.match(dataset_id):
        raise PipelineError("dataset_id 只允许小写字母开头、a-z0-9_，最长 32 字符: %r" % dataset_id)
    if dataset_id == "all":
        raise PipelineError("dataset_id 不能使用保留字 all")
    if expected_id and dataset_id != expected_id:
        raise PipelineError("目录名 %s 与 dataset.json 中 dataset_id=%s 不一致" % (expected_id, dataset_id))

    _require_text(spec.get("display_name"), "display_name")
    prefix = _require_text(spec.get("table_prefix"), "table_prefix")
    if not PREFIX_RE.match(prefix):
        raise PipelineError("非法 table_prefix: %r" % prefix)

    location = _require_text(spec.get("hdfs_location"), "hdfs_location")
    if not location.startswith("/") or location.startswith("//"):
        raise PipelineError("hdfs_location 必须是以单个 / 开头的 HDFS 绝对路径: %r" % location)
    if any(ch in location for ch in ("'", '"', ";", "`", "\\", "\r", "\n")) or any(ch.isspace() for ch in location):
        raise PipelineError("hdfs_location 含不安全字符: %r" % location)
    if "${" in location:
        raise PipelineError("hdfs_location 不能包含 Hive 变量占位符: %r" % location)

    try:
        row_count = int(spec.get("row_count"))
    except (TypeError, ValueError):
        raise PipelineError("row_count 必须是整数")
    if row_count <= 0:
        raise PipelineError("row_count 必须大于 0；空数据集不允许进入管道")

    cols = spec.get("columns")
    if not isinstance(cols, list) or not cols:
        raise PipelineError("columns 必须是非空数组")
    if len(cols) > MAX_COLUMNS:
        raise PipelineError("列数 %d 超过当前骨架上限 %d" % (len(cols), MAX_COLUMNS))

    seen = set()
    for i, col in enumerate(cols, 1):
        if not isinstance(col, dict):
            raise PipelineError("columns[%d] 必须是对象" % i)
        name = _require_text(col.get("name"), "columns[%d].name" % i)
        if "${" in name:
            raise PipelineError("列名不能包含 Hive 变量占位符: %r" % name)
        if name in seen:
            raise PipelineError("列名重复，无法无歧义分析: %r" % name)
        seen.add(name)
        if int(col.get("index", i)) != i:
            raise PipelineError("columns[%d].index 必须等于 %d" % (i, i))
        hive_type = str(col.get("hive_type") or "").strip().lower()
        if hive_type not in COLUMN_TYPES:
            raise PipelineError("列 %r 的 hive_type=%r 不受支持" % (name, hive_type))
    return spec


def dataset_spec_path(dataset_id, root=None):
    root = resolve_root(root)
    return root / DATASET_DIR / dataset_id / "dataset.json"


def load_dataset_spec(dataset_id, root=None):
    if not DATASET_RE.match(str(dataset_id or "")):
        raise PipelineError("非法 dataset_id: %r" % dataset_id)
    path = dataset_spec_path(dataset_id, root)
    if not path.is_file():
        raise PipelineError("找不到数据集描述: %s" % path)
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineError("读取 dataset.json 失败: %s" % exc)
    return validate_dataset_spec(spec, expected_id=dataset_id)


def _clean_sql_ref(sql_ref, line_no):
    ref = str(sql_ref or "").strip()
    if not ref:
        raise PipelineError("manifest 第 %d 行缺少 SQL 路径" % line_no)
    posix = PurePosixPath(ref.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise PipelineError("manifest 第 %d 行 SQL 路径必须是引擎目录内的相对路径: %r" % (line_no, ref))
    return str(posix)


def _parse_manifest_line(raw, line_no, root):
    line = raw.rstrip("\r\n")
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    parts = line.split("\t")
    if len(parts) != 5:
        raise PipelineError("manifest 第 %d 行应有 5 个制表符分隔字段，实际 %d 个" % (line_no, len(parts)))
    dataset_id, node_id, layer, requires, sql_ref = [p.strip() for p in parts]
    if not DATASET_RE.match(dataset_id):
        raise PipelineError("manifest 第 %d 行 dataset_id 非法: %r" % (line_no, dataset_id))
    if not NODE_RE.match(node_id):
        raise PipelineError("manifest 第 %d 行 node_id 非法: %r" % (line_no, node_id))
    if layer not in LAYERS:
        raise PipelineError("manifest 第 %d 行 layer 非法: %r" % (line_no, layer))
    reqs = [] if requires in ("", "-") else [x.strip() for x in requires.split(",") if x.strip()]
    if len(reqs) != len(set(reqs)):
        raise PipelineError("manifest 第 %d 行 requires 有重复节点" % line_no)
    if node_id in reqs:
        raise PipelineError("manifest 第 %d 行节点不能依赖自身: %s" % (line_no, node_id))
    return {
        "dataset_id": dataset_id,
        "node_id": node_id,
        "layer": layer,
        "requires": reqs,
        "sql": _clean_sql_ref(sql_ref, line_no),
        "line_no": line_no,
        "root": root,
    }


def load_manifest(root=None):
    root = resolve_root(root)
    path = root / MANIFEST_NAME
    if not path.exists():
        return {}
    datasets = {}
    seen = set()
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, raw in enumerate(fh, 1):
            node = _parse_manifest_line(raw, line_no, root)
            if node is None:
                continue
            key = (node["dataset_id"], node["node_id"])
            if key in seen:
                raise PipelineError("manifest 重复节点: dataset=%s node=%s" % key)
            seen.add(key)
            datasets.setdefault(node["dataset_id"], []).append(node)
    for dataset_id, nodes in datasets.items():
        ids = {n["node_id"] for n in nodes}
        for node in nodes:
            for dep in node["requires"]:
                if dep not in ids:
                    raise PipelineError("%s/%s 依赖不存在的节点 %s" % (dataset_id, node["node_id"], dep))
    return datasets


def select_nodes(manifest, dataset_id, only_node=None):
    nodes = manifest.get(dataset_id)
    if not nodes:
        raise PipelineError("manifest 中没有数据集 %s" % dataset_id)
    by_id = {n["node_id"]: n for n in nodes}
    if only_node and only_node not in by_id:
        raise PipelineError("%s 没有节点 %s" % (dataset_id, only_node))
    order = []
    state = {}

    def visit(node_id):
        mark = state.get(node_id, 0)
        if mark == 1:
            raise PipelineError("%s 的节点依赖存在环: %s" % (dataset_id, node_id))
        if mark == 2:
            return
        state[node_id] = 1
        node = by_id[node_id]
        for dep in node["requires"]:
            visit(dep)
        state[node_id] = 2
        order.append(node)

    if only_node:
        visit(only_node)
    else:
        for node in nodes:
            visit(node["node_id"])
    return order


def resolve_sql_path(root, sql_ref):
    root = resolve_root(root)
    path = (root / sql_ref).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise PipelineError("SQL 路径越出引擎目录: %s" % sql_ref)
    return path


def scan_sql_vars(path):
    text = Path(path).read_text(encoding="utf-8")
    return set(SQL_VAR_RE.findall(text)), text


def validate_engine(root=None):
    root = resolve_root(root)
    manifest = load_manifest(root)
    report = []
    for dataset_id in manifest:
        spec = load_dataset_spec(dataset_id, root)
        nodes = select_nodes(manifest, dataset_id)
        for node in nodes:
            sql_path = resolve_sql_path(root, node["sql"])
            if not sql_path.is_file():
                raise PipelineError("节点 %s/%s 的 SQL 不存在: %s" % (dataset_id, node["node_id"], sql_path))
            used, text = scan_sql_vars(sql_path)
            if not text.strip():
                raise PipelineError("节点 SQL 为空: %s" % sql_path)
            unknown = sorted(used - SQL_VARS)
            if unknown:
                raise PipelineError("节点 %s/%s 使用了未定义变量: %s"
                                    % (dataset_id, node["node_id"], ", ".join(unknown)))
        report.append((dataset_id, spec, len(nodes)))
    return report


def _manifest_header():
    return [
        "# Generic four-layer pipeline manifest.",
        "# Columns: dataset_id<TAB>node_id<TAB>layer<TAB>requires<TAB>sql_path",
        "# requires is a comma-separated node list in the same dataset; use - for none.",
        "# Do not hand-edit table names here: they are generated by prepare_dataset.py.",
    ]


def upsert_dataset_nodes(dataset_id, display_name, node_rows, root=None):
    root = resolve_root(root)
    if not DATASET_RE.match(dataset_id):
        raise PipelineError("非法 dataset_id: %r" % dataset_id)
    path = root / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = _manifest_header()
    if path.exists():
        kept = []
        with path.open("r", encoding="utf-8-sig") as fh:
            for line_no, raw in enumerate(fh, 1):
                node = _parse_manifest_line(raw, line_no, root)
                if node is None:
                    kept.append(raw.rstrip("\r\n"))
                elif node["dataset_id"] != dataset_id:
                    kept.append(raw.rstrip("\r\n"))
    safe_name = str(display_name or dataset_id).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    kept.append("# dataset %s | %s" % (dataset_id, safe_name[:120]))
    for node_id, layer, requires, sql_ref in node_rows:
        kept.append("\t".join([dataset_id, node_id, layer, requires or "-", sql_ref]))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(kept).rstrip("\n") + "\n")
    os.replace(str(tmp), str(path))
    return path
