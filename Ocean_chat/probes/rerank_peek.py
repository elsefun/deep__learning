# -*- coding: utf-8 -*-
"""
rerank_peek.py —— 看被 rerank 降位的题（20937/48887/166）精排池里到底谁排在了 gold 前面。
判断降位是"真伤"(别的题的 chunk 压过它) 还是"虚惊"(同 title 的兄弟 chunk 占位)。

跑法：
    ../venv/Scripts/python.exe rerank_peek.py 20937 48887 166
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
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CSV = HERE / "eval" / "eval_result_retrieval.csv"
RECALL = 30


def get_rows(idx_list):
    rows = {r["idx"]: r for r in csv.DictReader(io.open(CSV, encoding="utf-8", newline=""))}
    return [rows[i] for i in idx_list if i in rows]


def main():
    idx_list = sys.argv[1:] or ["20937", "48887", "166"]
    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding, COLLECTION_NAME)
    import torch
    from sentence_transformers import CrossEncoder

    my_embedding = load_embedding()
    client = init_milvus_lite()
    collection = COLLECTION_NAME
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3",
                            cache_folder=str(HERE / "huggingface_cache"),
                            max_length=512,
                            device="cuda" if torch.cuda.is_available() else "cpu")
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}

    rows = get_rows(idx_list)
    embs = get_batch_embedding([r["question"] for r in rows], my_embedding)

    for row, emb in zip(rows, embs):
        q = emb.tolist() if hasattr(emb, "tolist") else emb
        gold = row["gold_title"]
        print("=" * 72)
        print(f"[idx {row['idx']}]")
        print(f"  提问: {row['question'][:70]}")
        print(f"  gold: {gold[:70]}")
        pool = {}   # id -> {"title":…, "text":…}，和尺子 D 路一致：只把 text 喂给 reranker
        for anns in ("vector", "title_vector"):
            res = client.search(collection_name=collection, data=[q], anns_field=anns,
                                search_params=search_params, limit=RECALL,
                                output_fields=["title", "text"])
            for h in res[0]:
                if h["id"] not in pool:
                    pool[h["id"]] = {"title": h["entity"]["title"], "text": h["entity"]["text"]}
        items = list(pool.items())
        pairs = [(row["question"], ent["text"]) for _, ent in items]
        raw = reranker.predict(pairs)
        scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        print(f"  候选池 {len(items)} 条，rerank 前 10 名（只读正文）：")
        for n, ((cid, ent), sc) in enumerate(sorted(zip(items, scores), key=lambda t: t[1], reverse=True)[:10], 1):
            title = ent["title"]
            mark = " ◀◀ gold" if title == gold else ""
            print(f"    {n:>2}. {sc:.3f}  {title[:50]}{mark}")


if __name__ == "__main__":
    main()
