# -*- coding: utf-8 -*-
"""test_charts.py —— 出图这条链路的尺子（不连数据库、不开浏览器）。

量四件事：
  1. 每张图的 option 结构对不对（几条 series、轴怎么排、数据有没有 NaN）
  2. 排序/对齐对不对（年份升序、水层从浅到深、断面缺层补 None 而不是错位）
  3. option 能不能 JSON 序列化（前端拿到的是 JSON，不是 Python 对象）
  4. 接线：main_web 的路由/工具、index.html 的按钮和脚本、静态库文件都在

为什么不连数据库：这一层量的是"给定这些行，图画成什么样"。真取数在
ocean_db.fetch_metric 里，连库与否是另一个故障面（VM 没开、MySQL 没起）。
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from engines import ocean_charts as oc

OK, FAIL = [], []


def check(name, cond, detail=None):
    (OK if cond else FAIL).append(name)
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond or detail is None else "   <<< %r" % (detail,)))


def d(cols, rows, cn="x", table="t", key="x"):
    return {"cols": cols, "rows": rows, "cn": cn, "table": table, "key": key}


# ============================================================
print("=== 1. 海温年度趋势（折线 × 3）===")
TEMP = d(["year", "avg_temp", "min_temp", "max_temp", "grid_count"],
         [(2021, 22.77, -1.73, 30.63, 4075),
          (2018, 22.63, -1.58, 30.41, 4076),
          (2022, 22.80, -1.82, 30.73, 4074),
          (2019, 22.70, -1.60, 30.50, 4075),
          (2020, 22.65, -1.70, 30.60, 4076)])
c = oc._temp_trend(TEMP)
opt = c["option"]
check("三条线（年均/最低/最高）", len(opt["series"]) == 3, len(opt["series"]))
check("年份按升序排（数据库 ORDER BY 靠不住时这里兜住）",
      opt["xAxis"]["data"] == ["2018", "2019", "2020", "2021", "2022"], opt["xAxis"]["data"])
check("年均值跟输入对齐", opt["series"][0]["data"][0] == 22.63, opt["series"][0]["data"][0])
check("图例名字对得上", [s["name"] for s in opt["series"]] == ["年均", "最低", "最高"])
check("y 轴留了 °C 单位", opt["yAxis"]["name"] == "°C", opt["yAxis"]["name"])
check("每张图带标题/副标题/注释（前端直接读）",
      all(c.get(k) for k in ("title", "subtitle", "note")))

print("\n=== 2. 渔船规模（柱 + 线，双轴）===")
SIZE = d(["year", "vessel_count", "avg_length", "avg_power", "avg_tonnage"],
         [(2022, 31596, 25.84, 423.0, 178.93),
          (2018, 23228, 25.59, 421.34, 181.21),
          (2019, 26000, 25.6, 421.0, 180.0),
          (2020, 27000, 25.7, 422.0, 179.5),
          (2021, 28393, 25.62, 419.07, 178.94)])
c = oc._vessel_size(SIZE)
opt = c["option"]
check("柱 + 线两条 series", [s["type"] for s in opt["series"]] == ["bar", "line"],
      [s["type"] for s in opt["series"]])
check("线绑在右轴（yAxisIndex=1）", opt["series"][1].get("yAxisIndex") == 1)
check("两个 y 轴（艘 / 米）",
      len(opt["yAxis"]) == 2 and opt["yAxis"][0]["name"] == "艘" and opt["yAxis"][1]["name"] == "米")
check("年份升序", opt["xAxis"]["data"][0] == "2018" and opt["xAxis"]["data"][-1] == "2022")

print("\n=== 3. 渔船类型（横向条形，17 类）===")
TYPES = d(["vessel_class", "vessel_count", "avg_length", "avg_power", "avg_tonnage"],
          [("trawlers", 24142, 26.0, 400.0, 180.0),
           ("seiners", 5, 31.1, 489.6, 159.2),
           ("trollers", 46, 18.4, 161.8, 46.6),
           ("dredge_fishing", 640, 19.55, 273.3, 73.4)])
c = oc._vessel_type(TYPES)
opt = c["option"]
check("横向条形：x 是数值轴、y 是类目轴",
      opt["xAxis"]["type"] == "value" and opt["yAxis"]["type"] == "category")
check("升序排（横向条形里最大的排最上面）",
      opt["series"][0]["data"] == [5, 46, 640, 24142], opt["series"][0]["data"])
check("类目名带了中文（trawlers → 拖网渔船）",
      "拖网渔船" in opt["yAxis"]["data"][-1], opt["yAxis"]["data"][-1])

print("\n=== 4. 渔船类型占比（环形，前 8 + 其他）===")
MANY = [("t%d" % i, 1000 - i * 10) for i in range(12)]
SHARE = d(["vessel_class", "vessel_count"], MANY)
c = oc._vessel_type_share(SHARE)
opt = c["option"]
items = opt["series"][0]["data"]
check("是饼图", opt["series"][0]["type"] == "pie")
check("前 8 类 + 其他 = 9 块", len(items) == 9, len(items))
check("最后一块叫『其他 4 类』", items[-1]["name"] == "其他 4 类", items[-1]["name"])
check("总数守恒（8 类 + 其他 = 全部）",
      sum(x["value"] for x in items) == sum(v for _, v in MANY),
      (sum(x["value"] for x in items), sum(v for _, v in MANY)))
check("tooltip 带百分比", "{d}%" in opt["tooltip"]["formatter"])

print("\n=== 5. 船旗国 Top20（横向条形）===")
FLAGS = [("CHN", 24694), ("TWN", 2613), ("USA", 2023), ("KOR", 1985)]
c = oc._flag_ranking(d(["flag", "vessel_count"], FLAGS))
opt = c["option"]
check("升序：中国在最后（= 最上面）", opt["yAxis"]["data"][-1].startswith("CHN"))
check("旗号后面带中文名", "中国" in opt["yAxis"]["data"][-1], opt["yAxis"]["data"][-1])
check("20 行的表给足高度（520）", c["height"] == 520, c["height"])

print("\n=== 6/7. 温度 / 盐度剖面（分组柱）===")
PROF = d(["section", "layer", "avg_temp", "min_temp", "max_temp", "cnt"],
         [("30N", "深海(>1000m)", 2.69, 1.46, 8.87, 8505),
          ("130E", "表层(0-100m)", 18.0, 10.0, 25.0, 4000),
          ("30N", "表层(0-100m)", 20.65, 10.75, 28.15, 4019),
          ("130E", "深层(500-1000m)", 4.0, 0.5, 9.0, 1188)])
c = oc._profile(PROF, "temp")
opt = c["option"]
check("水层从浅到深（不是按数据库返回顺序）",
      opt["xAxis"]["data"] == ["表层(0-100m)", "深层(500-1000m)", "深海(>1000m)"],
      opt["xAxis"]["data"])
check("两个断面各一条 series", len(opt["series"]) == 2, len(opt["series"]))
check("断面名翻成人话（30°N 断面）",
      any("30°N" in s["name"] for s in opt["series"]), [s["name"] for s in opt["series"]])
check("某断面缺的层补 None（不许错位成别人的数）",
      None in opt["series"][1]["data"], opt["series"][1]["data"])
SAL = d(["section", "layer", "avg_salinity", "min_salinity", "max_salinity", "cnt"],
        [("30N", "表层(0-100m)", 35.589, 27.0, 38.9, 4044),
         ("130E", "中层(100-500m)", 34.9, 34.1, 36.5, 2000)])
c2 = oc._profile(SAL, "salinity")
check("盐度图用 PSU 单位", c2["option"]["yAxis"]["name"] == "PSU", c2["option"]["yAxis"]["name"])

print("\n=== 8. option 必须是可 JSON 序列化的纯数据 ===")
for name, card in (("海温", oc._temp_trend(TEMP)), ("规模", oc._vessel_size(SIZE)),
                   ("类型", oc._vessel_type(TYPES)), ("占比", oc._vessel_type_share(SHARE)),
                   ("船旗", oc._flag_ranking(d(["flag", "vessel_count"], FLAGS))),
                   ("温度剖面", oc._profile(PROF, "temp")),
                   ("盐度剖面", c2)):
    try:
        blob = json.dumps(card, ensure_ascii=False, allow_nan=False)
        ok = len(blob) > 100
        detail = len(blob)
    except Exception as e:
        ok, detail = False, e
    check("%s：能序列化且没有 NaN/Infinity" % name, ok, detail)

print("\n=== 9. KPI 与数据表 ===")
kpis = oc._kpis({"temp_trend": TEMP, "vessel_size": SIZE,
                 "flag_ranking": d(["flag", "vessel_count"], FLAGS),
                 "temp_profile": PROF})
check("四个 KPI", len(kpis) == 4, kpis)
check("海温 KPI 取最后一年（2022）", "2022" in kpis[0]["label"], kpis[0])
check("渔船数带千分位", kpis[1]["value"] == "31,596 艘", kpis[1]["value"])
check("剖面样本是 cnt 求和", kpis[3]["value"] == "17,712 次", kpis[3]["value"])

print("\n=== 10. 不认识的指标要报错，且把可选项列出来 ===")
try:
    oc.metric_chart_text("不存在的指标")
    ok, msg = False, "(没抛)"
except ValueError as e:
    ok, msg = "temp_trend" in str(e) and "salinity_profile" in str(e), str(e)
check("ValueError 里带可用指标清单（给模型纠正用）", ok, msg)

print("\n=== 10b. 给模型看的表：raw 值翻中文 ===")
_dr = oc._display_rows("vessel_type", [("trawlers", 24142), ("unknown_x", 7)])
check("渔船类型翻成中文", _dr[0][0] == "trawlers 拖网渔船", _dr[0][0])
check("不认识的类型原样保留（不编）", _dr[1][0] == "unknown_x", _dr[1][0])
_df = oc._display_rows("flag_ranking", [("CHN", 24694)])
check("船旗国翻成中文", _df[0][0] == "CHN 中国", _df[0][0])
check("其它指标不动（年份表原样）",
      oc._display_rows("temp_trend", [(2022, 22.8)]) == [(2022, 22.8)])

print("\n=== 11. 接线：后端 / 前端 / 静态库 ===")
web = (BASE / "main_web.py").read_text(encoding="utf-8")
html = (BASE / "web" / "index.html").read_text(encoding="utf-8")
frag = BASE / "web" / "_frag_chart.html"
check("main_web 注册了 chart_metric", 'TOOL_CHART = "chart_metric"' in web)
check("chart_metric 真的接进了 PURE_TOOLS", "TOOL_CHART: ocean_charts.metric_chart_text" in web)
check("有 /charts/all（一键出图）", '@app.get("/charts/all")' in web)
check("有 /charts/one（聊天内嵌单图）", '@app.get("/charts/one")' in web)
check("流式会发 chart 事件", '"type": "chart"' in web)
check("整页那条路也接了图（chart_metric 传进页面上下文）",
      "chart_metric=chart_metric" in web)
check("路由提示词里有出图例子",
      'chart_metric", "args": {"metric": "temperature"}' in web)
check("模板文件存在且带 data-chart-metric", frag.exists() and
      "data-chart-metric" in frag.read_text(encoding="utf-8"))
check("首页有 📊 按钮（chartToggle）", 'id="chartToggle"' in html)
check("首页引了本地 echarts（不是 CDN）",
      'src="/static/echarts.min.js"' in html)
check("首页有取数逻辑（/charts/all + /charts/one）",
      '"/charts/all"' in html and '"/charts/one?metric="' in html)
lib = BASE / "web" / "static" / "echarts.min.js"
check("echarts.min.js 在本地（离线答辩也能画）",
      lib.exists() and lib.stat().st_size > 500 * 1024,
      lib.stat().st_size if lib.exists() else "(缺失)")

print("\n" + "=" * 60)
print("全部通过（%d 项）" % len(OK) if not FAIL else "失败 %d 项：%s" % (len(FAIL), FAIL))
sys.exit(0 if not FAIL else 1)
