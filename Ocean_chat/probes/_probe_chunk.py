# -*- coding: utf-8 -*-
"""一句话分辨两种解释：B 是「检索不到」，还是「只是排在 8 名之后」。

    拿 A 的标题当查询（最好的情况），**把召回深度拉到 30**，看 B 排第几。
    ★ 如果 B 落在 9~30 名 = 这根本不是多跳问题，是**同一篇文档只回了 1 块**。
      那 read_document（精读）就是它的解，而不是 agent 循环。
    ★ 如果 B 在 30 名开外 = 才是真的"检索不到"。

用法（先关网页）：../venv/Scripts/python.exe -X utf8 _probe_chunk.py
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io, json, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
DEEP = 30

PICK = [(30899,30901),(48578,48586),(14869,14865),(15203,15210),(13357,13358),
        (26182,26183),(47184,47194),(38854,38843),(13297,13293),(20691,18967),
        (37941,37914),(33457,33466),(29477,29471),(46281,46288),(26266,26221)]

def main():
    kb = json.load(io.open(HERE/"data"/"OceanInstruct-v0.2.json", encoding="utf-8"))
    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, rerank_search)
    import torch
    from sentence_transformers import CrossEncoder
    emb_model = load_embedding(); client = init_milvus_lite()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3",
                            cache_folder=str(HERE/"huggingface_cache"),
                            max_length=512, device=dev)
    print(f"reranker 已加载（{dev}）。{len(PICK)} 对，召回深度 {DEEP} …", flush=True)
    rows = []
    for i,(a,b) in enumerate(PICK,1):
        ta = kb[a]["conversations"][0]["value"].strip()
        tb = kb[b]["conversations"][0]["value"].strip()
        emb = get_batch_embedding([ta], emb_model)[0]
        hits = rerank_search(client, COLLECTION_NAME, emb, ta, top_k=DEEP,
                             recall=60, reranker=reranker, bm25_pool=10)
        got = [h["title"] for h in hits]
        rank = got.index(tb)+1 if tb in got else None
        rows.append((a,b,rank))
        print(f"  [{i:>2}] A.{a}→B.{b}  相差{abs(a-b):>5}  B 在 {rank if rank else '30+'} 名", flush=True)
    in8  = sum(1 for _,_,r in rows if r and r<=8)
    in30 = sum(1 for _,_,r in rows if r)
    print(f"\n  B 在 1~8 名 : {in8}   9~30 名 : {in30-in8}   30 名外 : {len(rows)-in30}")
    print("  ★ 落在 9~30 的那些 = 同一篇文档只回了 1 块，不是多跳")

if __name__ == "__main__":
    main()
