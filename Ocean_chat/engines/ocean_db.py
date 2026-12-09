# -*- coding: utf-8 -*-
"""ocean_db.py —— 海洋 ADS 服务层查询工具（给 Agent 用）。

定位：Hive 负责算，MySQL 负责供。Agent 只查 ADS 结果表，不碰原始 35G 数据。

两条入口：
  ocean_metric(metric, start_year, end_year)  —— 参数化指标，小模型也能选对
  query_ocean_sql(sql, limit)                 —— 只读 SQL，给在线引擎做 Text2SQL

两者都返回**可直接拼进提示词的文本**，出错抛 ValueError（沿用 agent_tools 的约定）。
"""
import os
import re
import time

import pymysql

HOST = os.environ.get("OCEAN_DB_HOST", "192.168.233.131")
PORT = int(os.environ.get("OCEAN_DB_PORT", "3306"))
USER = os.environ.get("OCEAN_DB_USER", "root")
PASSWORD = os.environ.get("OCEAN_DB_PASSWORD", "")
DATABASE = os.environ.get("OCEAN_DB_NAME", "ocean_results")

MAX_CHARS = 4000
DEFAULT_LIMIT = 200


def _need_password():
    if not PASSWORD:
        raise ValueError("MySQL 密码未配置：请设置环境变量 OCEAN_DB_PASSWORD")

# metric -> (表名, 展示列, 是否支持年份过滤, 中文名)
METRICS = {
    "temp_trend": ("temp_annual_trend", ["year", "avg_temp", "min_temp", "max_temp", "grid_count"], True, "海温年度趋势", "year ASC"),
    "vessel_size": ("vessel_size_trend", ["year", "vessel_count", "avg_length", "avg_power", "avg_tonnage"], True, "渔船规模年度变化", "year ASC"),
    "vessel_type": ("vessel_type_distribution", ["vessel_class", "vessel_count", "avg_length", "avg_power", "avg_tonnage"], False, "渔船类型分布", "vessel_count DESC"),
    "flag_ranking": ("flag_ranking_top20", ["flag", "vessel_count"], False, "船旗国 Top20", "vessel_count DESC"),
    "temp_profile": ("temp_profile_layer_stats", ["section", "layer", "avg_temp", "min_temp", "max_temp", "cnt"], False, "温度剖面分层", "section, layer"),
    "salinity_profile": ("salinity_profile_layer_stats", ["section", "layer", "avg_salinity", "min_salinity", "max_salinity", "cnt"], False, "盐度剖面分层", "section, layer"),
}
ALIASES = {
    "temperature": "temp_trend", "temp": "temp_trend", "temp_trend": "temp_trend",
    "vessel_size": "vessel_size", "vessel_type": "vessel_type",
    "flag": "flag_ranking", "flag_ranking": "flag_ranking",
    "temp_profile": "temp_profile", "salinity_profile": "salinity_profile",
    "温度趋势": "temp_trend", "海温趋势": "temp_trend", "温度": "temp_trend",
    "渔船规模": "vessel_size", "渔船数量": "vessel_size",
    "渔船类型": "vessel_type", "作业类型": "vessel_type",
    "船旗国": "flag_ranking", "国家": "flag_ranking",
    "温度剖面": "temp_profile", "剖面温度": "temp_profile",
    "盐度剖面": "salinity_profile", "剖面盐度": "salinity_profile",
}
TABLES = {v[0] for v in METRICS.values()}

_conn = None


def _connect():
    _need_password()
    global _conn
    if _conn is not None:
        try:
            _conn.ping()
            return _conn
        except Exception:
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None
    _conn = pymysql.connect(host=HOST, port=PORT, user=USER, password=PASSWORD,
                            database=DATABASE, charset="utf8mb4",
                            connect_timeout=5, read_timeout=30,
                            cursorclass=pymysql.cursors.Cursor)
    return _conn


def _fmt_cell(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%.4f" % v).rstrip("0").rstrip(".")
    return str(v)


def _render(cols, rows, title=""):
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    body = ["| " + " | ".join(_fmt_cell(x) for x in r) + " |" for r in rows]
    text = (title + "\n" if title else "") + "\n".join([head, sep] + body)
    text += "\n（共 %d 行）" % len(rows)
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n……（结果过长已截断，请缩小范围或加条件）"
    return text


def fetch_metric(metric, start_year=None, end_year=None):
    """按指标名取数，**不渲染** —— 文字回答和图表共用这一份口径。

    返回 {"key","cn","table","cols","rows"}；参数错抛 ValueError。
    为什么拆出来：图表要原始行列、文字要 Markdown 表。两处各写一遍 SQL，
    迟早出现"表里 22.8、图上画 22.6"这种对不上的账。
    """
    key = ALIASES.get(str(metric).strip(), str(metric).strip())
    if key not in METRICS:
        raise ValueError("不认识的指标：%s。可选：%s" % (
            metric, "、".join("%s(%s)" % (k, v[3]) for k, v in METRICS.items())))
    table, cols, year_ok, cn, order = METRICS[key]

    where, params = [], []
    if year_ok and (start_year is not None or end_year is not None):
        if start_year is not None:
            where.append("year >= %s"); params.append(int(start_year))
        if end_year is not None:
            where.append("year <= %s"); params.append(int(end_year))
    sql = "SELECT %s FROM `%s`" % (", ".join("`%s`" % c for c in cols), table)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY " + order

    conn = _connect()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return {"key": key, "cn": cn, "table": table, "cols": list(cols), "rows": rows}


def ocean_metric(metric, start_year=None, end_year=None):
    """按指标名查 ADS 结果表。"""
    d = fetch_metric(metric, start_year, end_year)
    return _render(d["cols"], d["rows"], "【%s】(%s)" % (d["cn"], d["table"]))


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|load|call|replace|rename|set|use)\b",
    re.I)
_TABLE_REF = re.compile(r"\b(?:from|join)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", re.I)


def query_ocean_sql(sql, limit=DEFAULT_LIMIT):
    """只读查询 ADS 层。任何写操作、多语句、未知表都会被拒绝。"""
    raw = str(sql).strip().rstrip(";").strip()
    if not raw:
        raise ValueError("SQL 为空")
    if ";" in raw:
        raise ValueError("只允许单条语句（检测到分号）")
    if "--" in raw or "/*" in raw or "#" in raw:
        raise ValueError("不允许注释语法")
    if not re.match(r"^(select|with|show|desc|describe)\b", raw, re.I):
        raise ValueError("只允许 SELECT / WITH / SHOW / DESC")
    if _FORBIDDEN.search(raw):
        raise ValueError("检测到写操作或危险关键字，已拒绝")

    refs = {m.group(1).lower() for m in _TABLE_REF.finditer(raw)}
    unknown = {r for r in refs if r not in TABLES}
    if unknown:
        raise ValueError("只能查询这些表：%s（收到未知表：%s）" % (", ".join(sorted(TABLES)), ", ".join(sorted(unknown))))

    lim = int(limit or DEFAULT_LIMIT)
    lim = max(1, min(lim, 1000))
    if not re.search(r"\blimit\s+\d+", raw, re.I):
        raw = raw + " LIMIT %d" % lim

    conn = _connect()
    t0 = time.time()
    with conn.cursor() as cur:
        cur.execute("START TRANSACTION READ ONLY")
        try:
            cur.execute(raw)
            cols = [d[0] for d in cur.description] if cur.description else ["result"]
            rows = cur.fetchall()
        finally:
            conn.rollback()
    ms = (time.time() - t0) * 1000
    text = _render(cols, rows)
    return text + "\n（耗时 %.1f ms，只读事务）" % ms


def get_schema():
    """把 ADS 表结构渲染成文本，供提示词/调试使用。"""
    conn = _connect()
    out = []
    with conn.cursor() as cur:
        for key, (table, cols, _year_ok, cn, _order) in METRICS.items():
            cur.execute("SELECT COUNT(*) FROM `%s`" % table)
            n = cur.fetchone()[0]
            out.append("%s（%s，%s，%d 行）：%s" % (key, table, cn, n, ", ".join(cols)))
    return "\n".join(out)


if __name__ == "__main__":
    print(get_schema())
    print()
    print(ocean_metric("温度趋势", 2018, 2022))
    print()
    print(query_ocean_sql("select vessel_class, vessel_count from vessel_type_distribution order by vessel_count desc", 3))