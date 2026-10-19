# -*- coding: utf-8 -*-
"""D1-c 复验：拿**写好的问句**再筛一遍。

【为什么还要筛一次】
    _screen_chain.py 的第一跳用的是 **A 的标题原文**，那是"最好的情况"——
    真人提问不会一字不差。我现在把题写成真人措辞了，措辞变了、
    ★ 而且问句里我塞进了"指向 B 的那半"的意思，这有可能**把 B 一起召回**。
    所以同一个判据必须**拿真问句重跑一遍**：
      ① A 在 top-8  （问句还是找得到入口）
      ② ★ B 不在 top-8 （单跳仍然拿不到答案的另一半）
      ③ 拿 T 查，B 在 top-8（链还接得上）

    ★ 只有三条同时成立的问句，才算"真多跳题"。
      过不了的说明我写的问句**自己把 B 挖出来了** —— 那这题是假的，回炉重写。

用法（★ 先关网页，Milvus 单进程锁）：
    ../venv/Scripts/python.exe -X utf8 _screen_q.py
产物：
    _chain_verdict.txt   给人读的判定表
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

QS = HERE / "data" / "_chain_questions.json"
KB_PATH = HERE / "data" / "OceanInstruct-v0.2.json"
OUT = HERE / "logs" / "_chain_verdict.txt"
TOP_K = 8
RECALL = 30
BM25_POOL = 10          # 跟线上一致


def main():
    # ★ 允许换一份题面（试"宽问句"风格时用），默认还是原文件
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else QS
    print(f"题面来自 {path.name}", flush=True)
    qs = json.load(io.open(path, encoding="utf-8"))
    kb = json.load(io.open(KB_PATH, encoding="utf-8"))

    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, rerank_search)
    import torch
    from sentence_transformers import CrossEncoder

    emb_model = load_embedding()
    client = init_milvus_lite()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3",
                            cache_folder=str(HERE / "huggingface_cache"),
                            max_length=512, device=dev)
    print(f"reranker 已加载（{dev}）。{len(qs)} 道，每道两次检索 …", flush=True)

    def rank_of(query, target_title):
        emb = get_batch_embedding([query], emb_model)[0]
        hits = rerank_search(client, COLLECTION_NAME, emb, query, top_k=TOP_K,
                             recall=RECALL, reranker=reranker, bm25_pool=BM25_POOL)
        got = [h["title"] for h in hits]
        return (got.index(target_title) + 1) if target_title in got else None, got

    rows = []
    for i, item in enumerate(qs, 1):
        a, b, t, q = item["a"], item["b"], item["term"], item["q"]
        ta = kb[a]["conversations"][0]["value"].strip()
        tb = kb[b]["conversations"][0]["value"].strip()

        a_rank, got = rank_of(q, ta)
        b_rank = (got.index(tb) + 1) if tb in got else None

        b_rank2 = None
        if a_rank is not None and b_rank is None:
            b_rank2, _ = rank_of(t, tb)

        ok = a_rank is not None and b_rank is None and b_rank2 is not None
        rows.append({**item, "a_rank": a_rank, "b_rank": b_rank,
                     "b_rank_via_term": b_rank2, "ok": ok})
        flag = "✓ 可用" if ok else "✗ 回炉"
        print(f"  [{i:>2}] A第{a_rank} B第{b_rank} 拿T查B第{b_rank2}  {flag}"
              f"   {q[:34]}", flush=True)

    n_ok = sum(1 for r in rows if r["ok"])
    print("\n" + "=" * 70)
    print(f"15 道写好的问句里，三条判据同时成立的：{n_ok}")
    print("=" * 70)

    lines = [f"# D1-c 复验：写好的问句拿真检索跑一遍（{n_ok}/{len(rows)} 存活）", ""]
    for i, r in enumerate(rows, 1):
        lines.append(f"{'✓' if r['ok'] else '✗'} {i:>2}. A第{r['a_rank']} "
                     f"B第{r['b_rank']} 拿T查B第{r['b_rank_via_term']}")
        lines.append(f"      问句 : {r['q']}")
        lines.append(f"      链   : A.{r['a']} --「{r['term']}」--> B.{r['b']}")
    lines.append("")
    lines.append("## 回炉的（写坏了，需要重写问句或换链）")
    for i, r in enumerate(rows, 1):
        if r["ok"]:
            continue
        why = ("问句自己把 B 挖出来了" if r["b_rank"] is not None
               else "问句召不回 A" if r["a_rank"] is None
               else "拿 T 也查不到 B")
        lines.append(f"  {i}. {why}  —— {r['q']}")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT.name}")


if __name__ == "__main__":
    main()
