# -*- coding: utf-8 -*-
"""
diag_miss.py —— 诊断 B 阶段剩的 2 条 miss，只为回答一个问题：

    B2 rerank 到底该把召回池挖多深？
    （gold 是这道题真正该命中的那条 chunk，靠它的 title 辨认）

    27565 / 39389 的 gold，在 content / question 两条向量路的 top-200 里排第几？
      在第几名 → rerank 能救：候选池里有正确的那条，只是没被排进前8，精排把它顶回来。
      不在里面 → rerank 救不了：池里根本没有答案，得先加大召回，或去知识库层治本。

跑法（在 Ocean_chat 目录下）：
    ../venv/Scripts/python.exe diag_miss.py
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线，跟 eval_retrieval 一致
import csv
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT_CSV = HERE / "eval" / "eval_result_retrieval.csv"   # 尺子的结果表：线上 B(A5) 漏了谁，从这里读
DEPTH = 200                                    # 每路召回多深（B2 候选池深度就参考这个）


def load_misses():
    """读尺子 CSV，挑出线上 B(A5) 漏的题（rrf 两列都空）。"""
    rows = []
    with open(OUT_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("rrf_strict") and not row.get("rrf_relaxed"):
                rows.append(row)
    return rows


def main():
    from ingest.OREantest import (init_milvus_lite, load_embedding,
                           get_batch_embedding, COLLECTION_NAME)
    from eval.eval_retrieval import find_gold_rank

    misses = load_misses()
    if not misses:
        print("尺子 CSV 里没有 B(A5) 漏的题，诊断没目标")
        return

    my_embedding = load_embedding()              # bge 向量模型
    client = init_milvus_lite()                  # 连本地 milvus
    collection = COLLECTION_NAME
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}
    embs = get_batch_embedding([m["question"] for m in misses], my_embedding)

    for m, emb in zip(misses, embs):
        print("=" * 72)
        print(f"[idx {m['idx']}]  lang={m['lang']}")
        print(f"  提问: {m['question'][:60]}")
        print(f"  gold: {m['gold_title'][:60]}")
        q = emb.tolist() if hasattr(emb, "tolist") else emb

        for anns_field, label in (("vector", "content 路(答案正文)"),
                                  ("title_vector", "question 路(原问题)")):
            res = client.search(collection_name=collection, data=[q],
                                anns_field=anns_field, search_params=search_params,
                                limit=DEPTH, output_fields=["title", "source"])
            hits = res[0]
            titles = [h["entity"]["title"] for h in hits]
            s, r = find_gold_rank(titles, m["gold_title"])
            where = (f"严格 @{s}" if s else "") + (f"宽松 @{r}" if r else "不在 top-" + str(DEPTH))
            print(f"\n  [{label}]  top-{DEPTH} 里 gold: {where}")

            # 前 8 名是谁在挤（宽松名次 r 落在前8时给 gold 打标）
            for k, h in enumerate(hits[:8], 1):
                t = h["entity"]["title"]
                mark = " ◀◀ gold" if (s and k == s) else (" ◀ gold(宽松)" if (r and k == r) else "")
                d = h.get("distance")
                ds = f"{d:.3f}" if d is not None else "?"
                print(f"    {k}. dist={ds}  {t[:46]}{mark}")

            # gold 若在前200：它跟第1名差多远（佐证"被挤得多狠"）
            if s:
                d_g = hits[s - 1].get("distance"); d_1 = hits[0].get("distance")
                dg = f"{d_g:.3f}" if d_g is not None else "?"
                d1 = f"{d_1:.3f}" if d_1 is not None else "?"
                print(f"    → gold 在第 {s} 名（距离 {dg}）vs 第1名（距离 {d1}）")
        print()


if __name__ == "__main__":
    main()
