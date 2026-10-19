# -*- coding: utf-8 -*-
"""一道题的答案在库里被切成几块？—— 一次捞回来本地数，别逐条查（逐条 4000 次太慢）。"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os, sys, collections
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from eval import eval_generation as G

w = G.web()
st = w.client.get_collection_stats(w.collection_name)
print("集合行数:", st)
n = int(st.get("row_count", 0))
rows = w.client.query(collection_name=w.collection_name, filter="id >= 0",
                      output_fields=["title"], limit=min(n, 60000))
print("捞回:", len(rows))
cnt = collections.Counter(r["title"] for r in rows)
dist = collections.Counter(cnt.values())
print("\n★ 每道题（title 精确相同）在库里的块数分布：")
for k in sorted(dist):
    print(f"   {k} 块 : {dist[k]} 道题")
tot = sum(dist.values())
multi = sum(v for k, v in dist.items() if k > 1)
print(f"\n   共 {tot} 道题，其中 {multi} 道（{multi/tot:.0%}）**不止 1 块**")
