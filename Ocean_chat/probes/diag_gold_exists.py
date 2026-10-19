# -*- coding: utf-8 -*-
"""
diag_gold_exists.py —— 查"gold 那条 QA 到底在不在 v2 库里"。

为什么会有这道题：入库去重按"内容向量内积>=0.95 判重复"删行，
万一某条评测题锚定的 QA 正文和另一题几乎一样，它可能整个被删 → 库里根本没有 gold，
那检索永远不可能命中它 —— 这是评测题/库的问题，不是检索的问题。

做法：按 title 精确匹配查库里每个 gold 出现几行。
    >0 行 → gold 在库，检索没命中的责任在检索侧（继续找检索的病）
    0 行 → gold 不在库，这道题根本没法被检索到（要修评测题或放宽去重）

跑法（在 Ocean_chat 目录下，不用加载 embedding 模型，很快）：
    ../venv/Scripts/python.exe diag_gold_exists.py
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import csv
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT_CSV = HERE / "eval" / "eval_result_retrieval.csv"   # 25 道题 + gold_title + 各路命中情况都在这里


def main():
    from ingest.OREantest import init_milvus_lite, COLLECTION_NAME

    rows = list(csv.DictReader(io.open(OUT_CSV, encoding="utf-8", newline="")))
    client = init_milvus_lite()
    collection = COLLECTION_NAME

    n_missing = 0
    for row in rows:
        gold = row["gold_title"]
        # title 是 varchar 字段，按字符串等值过滤；引号内别放双引号（标题不会有）
        expr = f'title == "{gold}"'
        got = client.query(collection_name=collection, filter=expr, output_fields=["id"])
        cnt = len(got)
        hit_online = bool(row["rrf_strict"] or row["rrf_relaxed"])
        if cnt == 0:
            n_missing += 1
            print(f"[缺失] idx {row['idx']} ({row['lang']})  库里没有 gold！")
            print(f"         gold: {gold[:70]}")
        elif cnt == 1:
            print(f"[单条] idx {row['idx']}  gold 恰有 1 行  id={got[0]['id']}")
        else:
            first_ids = [g["id"] for g in got[:3]]
            print(f"[多条] idx {row['idx']}  gold 有 {cnt} 行  前几行id={first_ids}")

    print(f"\n共 {len(rows)} 题，gold 完全不在库里的有 {n_missing} 题")


if __name__ == "__main__":
    main()
