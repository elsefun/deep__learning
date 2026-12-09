# -*- coding: utf-8 -*-
"""ocean_charts.py —— 把 ADS 指标变成 ECharts 配置（纯函数 + 一层取数）。

为什么单独一层：
  · option 是纯数据（dict），可以脱离浏览器单测：给定 5 行，算出几条 series、
    轴怎么排、有没有 NaN —— 这些都能在 tests/test_charts.py 里钉住；
  · 取数只走 ocean_db.fetch_metric 一条路，文字指标和图表共用同一份口径，
    不会出现"表格说 22.8、图上画 22.6"（两份实现必然漂移，这个项目吃过亏）；
  · 颜色/字号只在这里定义，前端只负责 echarts.setOption(option)。

图型不是随便挑的，按数据形状选：
  年度序列     → 折线（海温：年均 + 最低 + 最高三条）
  两个量纲     → 柱 + 线双轴（渔船数量 vs 平均船长）
  类别占比     → 环形图（前 8 类 + 其他）
  排名         → 横向条形（船旗国 Top20）
  分区分层     → 分组柱（2 个断面 × 4 个水层）

安全边界：只读 ADS 结果表，SQL 全写死在 ocean_db.METRICS 里；
本模块不接受用户传入的 SQL。
"""
import time

try:
    from . import ocean_db
except ImportError:                       # 被当脚本直接跑时
    import ocean_db

# ============================================================
#  常量
# ============================================================
CACHE_TTL = 60                            # 秒。按钮连点 / 多个页面同时开都不打数据库

C_BLUE, C_TEAL, C_GOLD = "#7fd3ff", "#4fd1c5", "#ffd166"
C_PINK, C_GREEN, C_PURPLE = "#ff8fa3", "#9ae66e", "#b39ddb"
AXIS, TEXT = "#9fc4e8", "#e6f4ff"
GRID_LINE = "rgba(255,255,255,.08)"
TOOLTIP_BG = "rgba(6,26,48,.94)"

ORDER = ("temp_trend", "vessel_size", "vessel_type", "vessel_type_share",
         "flag_ranking", "temp_profile", "salinity_profile")

TITLES = {
    "temp_trend": "海温年度趋势",
    "vessel_size": "渔船规模年度变化",
    "vessel_type": "渔船类型分布",
    "vessel_type_share": "渔船类型占比",
    "flag_ranking": "船旗国 Top20",
    "temp_profile": "温度剖面分层",
    "salinity_profile": "盐度剖面分层",
}

LAYERS = ("表层(0-100m)", "中层(100-500m)", "深层(500-1000m)", "深海(>1000m)")

_VESSEL_CN = {
    "trawlers": "拖网渔船", "fishing": "渔船(未分类)", "drifting_longlines": "漂流延绳钓",
    "set_gillnets": "定置刺网", "other_purse_seines": "其他围网",
    "set_longlines": "定置延绳钓", "dredge_fishing": "耙网捕捞",
    "pole_and_line": "竿钓", "fixed_gear": "定置渔具", "squid_jigger": "鱿鱼钓",
    "pots_and_traps": "笼壶陷阱", "tuna_purse_seines": "金枪鱼围网",
    "other_seines": "其他围网(小)", "trollers": "拖钓", "other_fishing": "其他渔业",
    "purse_seines": "围网", "seiners": "围网船",
}

_FLAG_CN = {
    "CHN": "中国", "TWN": "中国台湾", "USA": "美国", "KOR": "韩国", "JPN": "日本",
    "ESP": "西班牙", "VNM": "越南", "ITA": "意大利", "LKA": "斯里兰卡",
    "NOR": "挪威", "FRA": "法国", "GBR": "英国", "IND": "印度", "CAN": "加拿大",
    "TUR": "土耳其", "RUS": "俄罗斯", "ISL": "冰岛", "DNK": "丹麦",
    "NLD": "荷兰", "PRT": "葡萄牙",
}

_SECTION_CN = {"30N": "30°N 断面", "130E": "130°E 断面"}

_CACHE = {"ts": 0.0, "data": None}


# ============================================================
#  小工具（全部纯函数）
# ============================================================
def _num(v):
    """数据库回来的可能是 Decimal / int / float / None —— 一律变成 float 或 None。"""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _rows(d):
    return [dict(zip(d["cols"], r)) for r in d["rows"]]


def _cell(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return ("%.4f" % f).rstrip("0").rstrip(".")


def _table(cols, rows, max_rows=20):
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows[:max_rows]:
        lines.append("| " + " | ".join(_cell(v) for v in r) + " |")
    if len(rows) > max_rows:
        lines.append("……（只列前 %d 行，共 %d 行）" % (max_rows, len(rows)))
    return "\n".join(lines)


def _base(extra_grid=None):
    """所有图共用的那层样式：深色玻璃底、浅色字、细网格。"""
    grid = {"left": 56, "right": 28, "top": 52, "bottom": 42}
    if extra_grid:
        grid.update(extra_grid)
    return {
        "backgroundColor": "transparent",
        "textStyle": {"color": TEXT, "fontSize": 12},
        "tooltip": {"trigger": "axis", "backgroundColor": TOOLTIP_BG,
                    "borderColor": "rgba(140,200,255,.35)",
                    "textStyle": {"color": TEXT, "fontSize": 12}},
        "grid": grid,
        "legend": {"top": 8, "textStyle": {"color": AXIS, "fontSize": 11},
                   "itemWidth": 12, "itemHeight": 8},
    }


def _cat_axis(names, **kw):
    o = {"type": "category", "data": list(names),
         "axisLabel": {"color": AXIS, "fontSize": 11},
         "axisLine": {"lineStyle": {"color": "rgba(160,215,255,.35)"}},
         "axisTick": {"show": False}}
    o.update(kw)
    return o


def _val_axis(name="", **kw):
    o = {"type": "value", "name": name,
         "nameTextStyle": {"color": AXIS, "fontSize": 11},
         "axisLabel": {"color": AXIS, "fontSize": 11},
         "splitLine": {"lineStyle": {"color": GRID_LINE}},
         "axisLine": {"show": False}}
    o.update(kw)
    return o


def _card(key, title, subtitle, option, note, height=320):
    return {"key": key, "title": title, "subtitle": subtitle,
            "note": note, "height": height, "option": option}


# ============================================================
#  七张图（输入都是 fetch_metric 的 dict：{cols, rows, cn, table}）
# ============================================================
def _temp_trend(d):
    rows = sorted(_rows(d), key=lambda r: int(_num(r.get("year")) or 0))
    years = [str(int(_num(r.get("year")))) for r in rows]
    avg = [_num(r.get("avg_temp")) for r in rows]
    lo = [_num(r.get("min_temp")) for r in rows]
    hi = [_num(r.get("max_temp")) for r in rows]

    opt = _base()
    opt["tooltip"]["valueFormatter"] = "{value} °C"
    opt["xAxis"] = _cat_axis(years, boundaryGap=False)
    opt["yAxis"] = _val_axis("°C", scale=True)
    opt["series"] = [
        {"name": "年均", "type": "line", "smooth": True, "symbolSize": 8,
         "data": avg, "lineStyle": {"width": 3, "color": C_BLUE},
         "itemStyle": {"color": C_BLUE},
         "areaStyle": {"color": "rgba(127,211,255,.16)"}},
        {"name": "最低", "type": "line", "smooth": True, "symbolSize": 6,
         "data": lo, "lineStyle": {"width": 1.5, "type": "dashed", "color": C_GREEN},
         "itemStyle": {"color": C_GREEN}},
        {"name": "最高", "type": "line", "smooth": True, "symbolSize": 6,
         "data": hi, "lineStyle": {"width": 1.5, "type": "dashed", "color": C_GOLD},
         "itemStyle": {"color": C_GOLD}},
    ]
    return _card("temp_trend", TITLES["temp_trend"],
                 "全球 1° 网格按月聚合后的年度均值（ADS temp_annual_trend）",
                 opt,
                 "最低/最高是全球网格里的极值，不是同一个地点；年均线才代表整体。")


def _vessel_size(d):
    rows = sorted(_rows(d), key=lambda r: int(_num(r.get("year")) or 0))
    years = [str(int(_num(r.get("year")))) for r in rows]
    cnt = [_num(r.get("vessel_count")) for r in rows]
    length = [_num(r.get("avg_length")) for r in rows]

    opt = _base({"right": 58})
    opt["xAxis"] = _cat_axis(years)
    opt["yAxis"] = [
        _val_axis("艘"),
        _val_axis("米", splitLine={"show": False}),
    ]
    opt["series"] = [
        {"name": "渔船数量", "type": "bar", "data": cnt, "barMaxWidth": 42,
         "itemStyle": {"color": "rgba(127,211,255,.55)", "borderRadius": [6, 6, 0, 0]}},
        {"name": "平均船长", "type": "line", "yAxisIndex": 1, "smooth": True,
         "symbolSize": 8, "data": length,
         "lineStyle": {"width": 3, "color": C_GOLD}, "itemStyle": {"color": C_GOLD}},
    ]
    return _card("vessel_size", TITLES["vessel_size"],
                 "船数（柱，左轴）与平均船长（线，右轴）放在同一时间轴上看",
                 opt,
                 "两个量纲差了两个数量级，所以用双轴；不要拿柱高和线高直接比大小。")


def _vessel_type(d):
    rows = _rows(d)
    rows = [r for r in rows if _num(r.get("vessel_count")) is not None]
    rows.sort(key=lambda r: _num(r.get("vessel_count")) or 0)      # 横向条形：小的在下
    names = ["%s %s" % (r.get("vessel_class"), _VESSEL_CN.get(str(r.get("vessel_class")), ""))
             for r in rows]
    vals = [_num(r.get("vessel_count")) for r in rows]

    opt = _base({"left": 150, "right": 56, "bottom": 34})
    opt["tooltip"] = {"trigger": "axis", "axisPointer": {"type": "shadow"},
                      "backgroundColor": TOOLTIP_BG,
                      "borderColor": "rgba(140,200,255,.35)",
                      "textStyle": {"color": TEXT}}
    opt["xAxis"] = _val_axis("艘")
    opt["yAxis"] = _cat_axis(names, axisLabel={"color": AXIS, "fontSize": 10})
    opt["series"] = [{
        "type": "bar", "data": vals, "barMaxWidth": 16,
        "itemStyle": {"color": C_TEAL, "borderRadius": [0, 4, 4, 0]},
        "label": {"show": True, "position": "right", "color": AXIS,
                  "fontSize": 10, "formatter": "{c}"},
    }]
    return _card("vessel_type", TITLES["vessel_type"],
                 "17 类作业方式，按船数排序（ADS vessel_type_distribution）",
                 opt,
                 "拖网一类就占了一半以上，看结构比看绝对数更有意义。")


def _vessel_type_share(d):
    rows = _rows(d)
    rows = [r for r in rows if _num(r.get("vessel_count")) is not None]
    rows.sort(key=lambda r: _num(r.get("vessel_count")) or 0, reverse=True)
    top, rest = rows[:8], rows[8:]
    items = [{"name": "%s %s" % (r.get("vessel_class"),
                                 _VESSEL_CN.get(str(r.get("vessel_class")), "")),
              "value": _num(r.get("vessel_count"))} for r in top]
    if rest:
        items.append({"name": "其他 %d 类" % len(rest),
                      "value": sum(_num(r.get("vessel_count")) or 0 for r in rest)})

    opt = {
        "backgroundColor": "transparent",
        "textStyle": {"color": TEXT, "fontSize": 12},
        "tooltip": {"trigger": "item", "backgroundColor": TOOLTIP_BG,
                    "borderColor": "rgba(140,200,255,.35)",
                    "textStyle": {"color": TEXT},
                    "formatter": "{b}<br/>{c} 艘（{d}%）"},
        "legend": {"bottom": 0, "textStyle": {"color": AXIS, "fontSize": 10},
                   "itemWidth": 10, "itemHeight": 7},
        "color": [C_BLUE, C_TEAL, C_GOLD, C_PINK, C_GREEN, C_PURPLE,
                  "#f6c177", "#8fb6d8"],
        "series": [{
            "type": "pie", "radius": ["42%", "68%"], "center": ["50%", "45%"],
            "avoidLabelOverlap": True,
            "itemStyle": {"borderColor": "rgba(6,26,48,.85)", "borderWidth": 2},
            "label": {"color": AXIS, "fontSize": 10, "formatter": "{b}\n{d}%"},
            "labelLine": {"lineStyle": {"color": "rgba(160,215,255,.35)"}},
            "data": items,
        }],
    }
    return _card("vessel_type_share", TITLES["vessel_type_share"],
                 "同一份数据换一种看法：前 8 类 + 其他（占比）",
                 opt,
                 "环形图看的是结构；要精确数字还是看左边那张条形图。", height=340)


def _flag_ranking(d):
    rows = _rows(d)
    rows = [r for r in rows if _num(r.get("vessel_count")) is not None]
    rows.sort(key=lambda r: _num(r.get("vessel_count")) or 0)
    names = ["%s %s" % (r.get("flag"), _FLAG_CN.get(str(r.get("flag")), "")) for r in rows]
    vals = [_num(r.get("vessel_count")) for r in rows]

    opt = _base({"left": 118, "right": 64, "bottom": 34})
    opt["tooltip"] = {"trigger": "axis", "axisPointer": {"type": "shadow"},
                      "backgroundColor": TOOLTIP_BG,
                      "borderColor": "rgba(140,200,255,.35)",
                      "textStyle": {"color": TEXT}}
    opt["xAxis"] = _val_axis("艘")
    opt["yAxis"] = _cat_axis(names, axisLabel={"color": AXIS, "fontSize": 10})
    opt["series"] = [{
        "type": "bar", "data": vals, "barMaxWidth": 13,
        "itemStyle": {"color": C_GOLD, "borderRadius": [0, 4, 4, 0]},
        "label": {"show": True, "position": "right", "color": AXIS,
                  "fontSize": 10, "formatter": "{c}"},
    }]
    return _card("flag_ranking", TITLES["flag_ranking"],
                 "按船旗国统计的渔船数（ADS flag_ranking_top20）",
                 opt,
                 "中国籍占绝对多数（约 2.47 万艘），这张图回答的是「谁在作业」。",
                 height=520)


def _profile(d, kind):
    rows = _rows(d)
    col = "avg_temp" if kind == "temp" else "avg_salinity"
    unit = "°C" if kind == "temp" else "PSU"
    vals = {}
    for r in rows:
        section = str(r.get("section"))
        layer = str(r.get("layer"))
        v = _num(r.get(col))
        if layer not in LAYERS or v is None:
            continue
        vals.setdefault(section, {})[layer] = v

    sections = sorted(vals.keys(), key=lambda s: (s != "30N", s))
    layers = [l for l in LAYERS if any(l in vals[s] for s in sections)]
    opt = _base({"bottom": 46})
    opt["xAxis"] = _cat_axis(layers)
    opt["yAxis"] = _val_axis(unit)
    series = []
    colors = [C_BLUE, C_PINK, C_TEAL, C_GOLD]
    for i, s in enumerate(sections):
        data = [vals[s].get(l) for l in layers]
        series.append({"name": _SECTION_CN.get(s, s), "type": "bar", "data": data,
                       "barMaxWidth": 34,
                       "itemStyle": {"color": colors[i % len(colors)],
                                     "borderRadius": [5, 5, 0, 0]}})
    opt["series"] = series
    key = "temp_profile" if kind == "temp" else "salinity_profile"
    return _card(key, TITLES[key],
                 "两个断面 × 四个水层的平均%s（ADS %s）" % ("温度" if kind == "temp" else "盐度",
                                                              "temp_profile_layer_stats"
                                                              if kind == "temp" else
                                                              "salinity_profile_layer_stats"),
                 opt,
                 "横轴按深度从浅到深；同一层两个断面一比，就能看出锋面/水团差异。")


_BUILDERS = {
    "temp_trend": _temp_trend,
    "vessel_size": _vessel_size,
    "vessel_type": _vessel_type,
    "flag_ranking": _flag_ranking,
    "temp_profile": lambda d: _profile(d, "temp"),
    "salinity_profile": lambda d: _profile(d, "salinity"),
}


# ============================================================
#  KPI 与汇总
# ============================================================
def _kpis(data):
    out = []
    tt = _rows(data["temp_trend"]) if "temp_trend" in data else []
    if tt:
        last = max(tt, key=lambda r: int(_num(r.get("year")) or 0))
        out.append({"label": "海温年均（%s）" % int(_num(last.get("year"))),
                    "value": "%.2f °C" % _num(last.get("avg_temp"))})
    vs = _rows(data["vessel_size"]) if "vessel_size" in data else []
    if vs:
        last = max(vs, key=lambda r: int(_num(r.get("year")) or 0))
        out.append({"label": "渔船数量（%s）" % int(_num(last.get("year"))),
                    "value": format(int(_num(last.get("vessel_count")) or 0), ",") + " 艘"})
    if "flag_ranking" in data:
        out.append({"label": "船旗国覆盖", "value": "%d 个" % len(data["flag_ranking"]["rows"])})
    if "temp_profile" in data:
        total = sum(_num(r.get("cnt")) or 0 for r in _rows(data["temp_profile"]))
        out.append({"label": "剖面观测样本", "value": format(int(total), ",") + " 次"})
    return out


def build_all():
    """取 6 张表 → 7 张图 + KPI。一张图失败不影响其它图，但错误必须带回去（不许静默）。"""
    t0 = time.time()
    data, errors = {}, []
    for key in ("temp_trend", "vessel_size", "vessel_type", "flag_ranking",
                "temp_profile", "salinity_profile"):
        try:
            data[key] = ocean_db.fetch_metric(key)
        except Exception as e:
            errors.append({"key": key, "title": TITLES[key], "error": str(e)})

    charts = []
    for key in ORDER:
        try:
            if key == "vessel_type_share":
                if "vessel_type" in data:
                    charts.append(_vessel_type_share(data["vessel_type"]))
            elif key in data:
                charts.append(_BUILDERS[key](data[key]))
        except Exception as e:
            errors.append({"key": key, "title": TITLES[key], "error": str(e)})

    if not charts:
        first = errors[0]["error"] if errors else "没有取到任何数据"
        raise RuntimeError(first)

    return {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "hadoop1 · MySQL ocean_results · ADS 层",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "kpis": _kpis(data), "charts": charts, "errors": errors}


def build_all_cached(force=False):
    now = time.time()
    if not force and _CACHE["data"] and now - _CACHE["ts"] < CACHE_TTL:
        return _CACHE["data"]
    data = build_all()
    _CACHE["ts"], _CACHE["data"] = now, data
    return data


def chart_payload(metric):
    """单张图。metric 支持 ocean_db.ALIASES 里的中文/英文别名。"""
    raw = str(metric or "").strip()
    key = ocean_db.ALIASES.get(raw, raw)
    if key == "vessel_type_share":
        return _vessel_type_share(ocean_db.fetch_metric("vessel_type"))
    if key not in _BUILDERS:
        raise ValueError("不认识的指标：%s。可画的：%s" % (
            metric, "、".join("%s(%s)" % (k, TITLES[k]) for k in ORDER)))
    return _BUILDERS[key](ocean_db.fetch_metric(key))


def _display_rows(key, rows):
    """给模型看的表：raw 类名/旗号翻成中文。只改**展示**，查询口径一个字不动。

    图的轴已经翻了，回答里再吐 raw 值（fishing / CHN）在演示时很割裂；
    而这两列的值是固定的枚举，翻错的风险低于收益。
    """
    if key == "vessel_type":
        return [(("%s %s" % (r[0], _VESSEL_CN.get(str(r[0]), ""))).strip(),) + tuple(r[1:])
                for r in rows]
    if key == "flag_ranking":
        return [(("%s %s" % (r[0], _FLAG_CN.get(str(r[0]), ""))).strip(),) + tuple(r[1:])
                for r in rows]
    return rows


def metric_chart_text(metric, start_year=None, end_year=None):
    """给模型看的工具结果：数据表 + 一句「图已生成」。"""
    raw = str(metric or "").strip()
    key = ocean_db.ALIASES.get(raw, raw)
    if key == "vessel_type_share":
        d = ocean_db.fetch_metric("vessel_type")
    elif key in _BUILDERS:
        d = ocean_db.fetch_metric(key, start_year, end_year)
    else:
        raise ValueError("不认识的指标：%s。可画的：%s" % (
            metric, "、".join("%s(%s)" % (k, TITLES[k]) for k in ORDER)))
    rows = _display_rows(key, d["rows"])
    head = "【%s】%s（%d 行）" % (d["cn"], d["table"], len(rows))
    # ★ 这里**不写**"图表已生成"之类的界面话术：模型会把工具返回的每句话都当事实复述，
    #   于是回答末尾多一句"图表已生成…"。图在不在是前端的事，不该由模型转述。
    return head + "\n" + _table(d["cols"], rows)


def selftest():
    """不连数据库的自检：造 5 行假数据，确认 option 结构没坏。"""
    fake = {
        "cols": ["year", "avg_temp", "min_temp", "max_temp", "grid_count"],
        "rows": [(2018, 22.6, -1.5, 30.4, 4076), (2019, 22.7, -1.6, 30.5, 4075),
                 (2020, 22.65, -1.7, 30.6, 4076), (2021, 22.77, -1.7, 30.63, 4075),
                 (2022, 22.8, -1.8, 30.73, 4074)],
        "cn": "海温年度趋势", "table": "temp_annual_trend",
        "key": "temp_trend",
    }
    card = _temp_trend(fake)
    assert len(card["option"]["series"]) == 3
    assert card["option"]["xAxis"]["data"][0] == "2018"
    return card


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), ensure_ascii=False, indent=1)[:600])
