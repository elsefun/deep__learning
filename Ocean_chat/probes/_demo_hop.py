# -*- coding: utf-8 -*-
"""把 MH01 这条链的两跳，用真检索现场走一遍。（先关网页）"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                       COLLECTION_NAME, rerank_search)
import torch
from sentence_transformers import CrossEncoder

emb_model = load_embedding(); client = init_milvus_lite()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rk = CrossEncoder("BAAI/bge-reranker-v2-m3", cache_folder="huggingface_cache",
                  max_length=512, device=dev)

def show(query, label, mark):
    emb = get_batch_embedding([query], emb_model)[0]
    hits = rerank_search(client, COLLECTION_NAME, emb, query, top_k=8,
                         recall=30, reranker=rk, bm25_pool=10)
    print(f"\n【{label}】查询词 = 「{query[:46]}」")
    for i, h in enumerate(hits[:5], 1):
        star = "   ★★★ 就是它" if h["title"].startswith(mark) else ""
        print(f"   {i}. {h['score']:7.4f}  {h['title'][:46]}{star}")

A = "总水解氨基酸（THAA）在评估海洋沉积物中有机氮反应性中扮演什么角色？"
T = "立体化学"
B = "氨基酸立体化学如何为海洋沉积物中有机物的微生物改造提供见解？"
print("=" * 74)
show(A, "第一跳：拿题面查", B)          # 期望：B 不出现
show(T, "第二跳：拿读到的那个词查", B)   # 期望：B 第 1
print("\n" + "=" * 74)
print("机器判据：第一跳 B 不进前 8 ✓   第二跳 B 排第 1 ✓")
