# -*- coding: utf-8 -*-
"""第二步：我把 30 个簇**人工命名**，落成 `list_topics` 要用的成品表。

【为什么命名这一步必须是人做的】
    聚类只告诉我"这 843 条题彼此很像"，它不知道这堆东西叫什么。
    让模型去命名有两个问题：
      ① 它会取个**好听但不准**的名字（看到"富钴结壳+多金属结核+稀土"多半叫成"海洋矿产资源开发"）
      ② 名字一旦错了**没有第二个人能发现** —— 目录是拿来挡编造的，
         名字本身编造 = 拿一条假事实去挡另一条假事实
    所以：机器给代表、我读代表、我写名字。这就是路线图里"必须离线生成、人工过一眼"的那一步。

【名字表怎么维护】
    下面 NAMES 按**聚类输出的名次**（=簇大小降序）排。
    ★ 改名字只改这里，重跑几秒就出新表 —— 不需要重新嵌入、不需要重新聚类。

用法：
    ../venv/Scripts/python.exe -X utf8 _name_topics.py
产物：
    data/kb_topics.json    ★ `list_topics` 运行时读的就是它
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

RAW = HERE / "data" / "_topics_raw.json"
OUT = HERE / "data" / "kb_topics.json"

# ============================================================
# ★ 人工命名表 —— 名次对应 `_topics_raw.txt` 里的簇号，我逐个读过代表题写的
# ============================================================
NAMES = [
    "沉积物粒度、物源与重矿物",            # 1  1314
    "沉积有机地球化学（碳氮比与同位素）",   # 2  1309
    "浮游植物群落与初级生产",              # 3  1149
    "河口泥沙输运与潮汐动力",              # 4  1142
    "底栖生态与生态系统功能",              # 5  1096
    "鱼类生理、环境胁迫与养殖",            # 6  1081
    "分子标记、遗传多样性与环境DNA",        # 7  1013
    "藻类生理与微藻培养",                  # 8  952
    "热带海气相互作用与热带气旋",           # 9  936
    "南海区域海洋学",                      # 10 929
    "海表温度与海洋上层热结构",            # 11 905
    "近岸波浪与海岸动力",                  # 12 886
    "海洋数值模拟与可预报性",              # 13 878
    "鱼类分布、洄游与环境因子",            # 14 853
    "波浪传播与近岸变形",                  # 15 847
    "深海矿产与多金属结核",                # 16 843
    "赤潮、潮汐与海岸带生态影响",          # 17 843
    "卫星遥感海洋监测",                    # 18 832
    "海洋观测技术与仪器",                  # 19 828
    "海洋地质构造与天然气水合物",          # 20 781
    "营养盐、盐度与淡水通量",              # 21 719
    "北极海冰与极地气候",                  # 22 677
    "南海地质构造与海盆地壳",              # 23 675
    "中尺度涡、上升流与悬浮体",            # 24 658
    "潮汐流与近岸水动力",                  # 25 577
    "水声与微波后向散射",                  # 26 563
    "海冰物理与海气热交换",                # 27 562
    "海底沉积物声学与物理性质",            # 28 516
    "波浪-结构物相互作用数值模拟",         # 29 423
    "厄尔尼诺与热带太平洋变率",            # 30 176
]


def main():
    raw = json.load(io.open(RAW, encoding="utf-8"))
    if len(NAMES) != len(raw):
        print(f"✗ 名字 {len(NAMES)} 条，簇 {len(raw)} 个 —— 对不上，先补齐名字")
        return 1
    # 名字不许重（重了等于把两个簇合并成一个，"问题数"就骗人了）
    dup = [n for n in set(NAMES) if NAMES.count(n) > 1]
    if dup:
        print(f"✗ 有重名：{dup}")
        return 1

    topics = []
    for i, (c, name) in enumerate(zip(raw, NAMES), 1):
        topics.append({
            "id": i,
            "name": name,
            "n": c["n_cn"],                 # ★ 中文问题数（见文件头：不报英文，避免估算）
            "eg": c["reps"][0] if c["reps"] else "",   # 离簇质心最近的那条 = 最像这个主题的题
        })

    doc = {
        "generated": "2026-10-16",
        "unit": "中文问题数",
        "n_cn": sum(t["n"] for t in topics),
        "n_en": 25130,
        "note": "按中文 title 用 bge-small-zh-v1.5 嵌入 + MiniBatchKMeans(K=30) 聚类，"
                "主题名人工命名。语料是中英对照（每题两份），所以英文问题数与之大致相同。",
        "topics": topics,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'#':>3}  {'问题数':>6}  主题名")
    print("-" * 62)
    for t in topics:
        print(f"{t['id']:>3}  {t['n']:>6}  {t['name']}")
    print("-" * 62)
    print(f"合计 {doc['n_cn']} 个中文问题（另有约 {doc['n_en']} 个英文对照版本）")
    print(f"→ {OUT.name}")


if __name__ == "__main__":
    sys.exit(main())
