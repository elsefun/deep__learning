# -*- coding: utf-8 -*-
"""一次性草稿工具：把候选 idx 的完整问答拉出来给人读（定题用，不是长期脚本）。

为什么要这一步：39389 那道题锚错了 gold 才暴露"gold 真能回答自己的题吗"这个问题。
所以定题之前必须把 ANSWERS 全文读一遍 —— 这一步不能自动化，脚本只负责把字吐出来。

用法： python dump_cand.py
输出： data/_cand_dump.txt （utf-8，用 Read 工具看，别直接 print 到 GBK 控制台）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
KB = HERE / "data" / "OceanInstruct-v0.2.json"
OUT = HERE / "data" / "_cand_dump.txt"

# 分组只是给人读的时候有层次，跟最终题型无关
GROUPS = {
    "多跳候选": {
        "深海沉积物分类": [22985, 29317],
        "南海SST": [3188, 25159],
        "声纳图像": [30998, 28029],
        "长棘海星": [30474, 45962],
        "鱼类肠道微生物": [32552, 49064],
        "EN Biot/孔隙度": [39708, 39000],
        "三疣梭子蟹": [13510, 13512],
        "嘉庚蛸": [27251, 27259, 27253],
        "EN coral": [24686, 24709],
        "海底沉积物工程": [48804, 30182],
    },
    "对比候选": {
        "海底滑坡/海岸滑坡": [11696, 33401],
        "赤潮/绿潮": [13492, 29718],
        "红藻/绿藻": [14769, 50083],
        "EN seagrass/mangrove": [39078, 42695],
        "浮游植物/浮游动物": [32119, 47289],
        "EN tsunami/typhoon": [40807, 40849],
    },
    "计算候选": {
        "EN second mode": [24515],
        "EN coral optimal": [24686],
        "EN Gracilaria": [41635],
        "卵径最大阶段": [13512],
        "海冰厚度/积雪": [28041],
        "河口盐度": [48372],
    },
}


def main():
    kb = json.loads(KB.read_text(encoding="utf-8"))
    print(f"库大小 {len(kb)}")
    lines = []
    for gname, topics in GROUPS.items():
        lines.append("=" * 78)
        lines.append(f"### {gname}")
        lines.append("=" * 78)
        for tname, idxs in topics.items():
            lines.append("")
            lines.append(f"--- {tname} ---")
            for ix in idxs:
                row = kb[ix]
                conv = row["conversations"]
                lines.append(f"\n[idx {ix}]  （该行 id={row.get('id')}，"
                             f"轮数={len(conv)}）")
                lines.append(f"  Q: {conv[0]['value'].strip()}")
                ans = conv[1]["value"].strip()
                lines.append(f"  A({len(ans)}字): {ans}")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"行数 {len(lines)} → {OUT}")


if __name__ == "__main__":
    main()
