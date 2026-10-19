# -*- coding: utf-8 -*-
"""近重复块探针（**不花钱、不调大模型**，只跑检索 + 本地 bge）

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../venv/Scripts/python.exe -X utf8 _probe_neardup.py

【量什么】一次**生产同款检索**真正塞进上下文的 8 份资料里，有多少对是
「**标题不同、内容高度重叠**」。余弦用跟入库去重同一个模型（bge-small-zh，已归一化）。

【为什么量这个】G1 那轮记账留了一条没修的观察：某轮 8 份里出现 **3 组标题不同、
内容高度重叠**的块（#2=#6、#3=#5）。`merge_siblings` 是按 title 分组的，
救不了它们 —— 它们白吃 12000 字预算，而 G3 已经量出「上下文本身才是值钱的东西」。

★★ 这是**先归因再上药**：探针只出数，不下结论。
   数太小（比如一题 0~1 对）就**不做**去重，别为罕见情况加一条会误伤的规则。

★ 注意入库去重阈值 SIM_THRESHOLD=0.95 已经在入库时用**同一个模型**拦过一遍，
  所以库里理论上不存在 >0.95 的块对；存量里这些"漏网的"必然落在 0.95 以下 ——
  探针要回答的正是「它们到底落在多少」。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from ingest.OREantest import (BM25_POOL_PROD, COLLECTION_NAME, get_batch_embedding,  # noqa: E402
                       get_embedding, init_milvus_lite, load_embedding,
                       rerank_search)
from core.context_builder import build_context, recall_for  # noqa: E402

TOP_N = 8
# 生产常量在 Ocean_RAG_online.py:53（那边会连带 import DeepSeek 客户端，探针不引它）
BUDGET = 12000
# 记下来的门槛：低于 0.80 的一律不看（那种远不算"重复"）
FLOOR = 0.80
BUCKETS = [0.95, 0.90, 0.85, 0.80]


def _load_questions():
    """三份题集合成一份问句表。题集本身就是「用户真会这么问」的样本。"""
    qs = []
    for x in json.load(open(BASE / "data" / "multihop_set2.json", encoding="utf-8")):
        qs.append(x["q"])
    for name in ("eval_set_hard.jsonl", "eval_set.jsonl"):
        p = BASE / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                qs.append(d.get("question") or d.get("q") or "")
    out, seen = [], set()
    for q in qs:
        q = (q or "").strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def main():
    qs = _load_questions()
    print("=" * 78)
    print(f"  近重复块探针：{len(qs)} 道题 × top_{TOP_N} 份资料（预算 {BUDGET} 字）")
    print("  ★ 只读库、只跑本地 bge，不调任何大模型 —— 不花钱")
    print("=" * 78)

    client = init_milvus_lite()
    emb_model = load_embedding()
    print("  模型 + 库就绪，开始检索…\n")

    pairs = []            # 全部 >=FLOOR 的块对（跨题）
    per_q = []            # 每题一行摘要
    for i, q in enumerate(qs, 1):
        emb = get_embedding(q, emb_model)
        hits = rerank_search(client, COLLECTION_NAME, emb, q,
                             top_k=recall_for(TOP_N), bm25_pool=BM25_POOL_PROD)
        built = build_context(hits, top_n=TOP_N, budget=BUDGET)
        groups = built["groups"]
        # bge 只吃 512 token，长文本后半段本来就不参与比较 —— 截断不影响余弦的可比性
        texts = [(g["text"] or "")[:800] for g in groups]
        if len(groups) < 2:
            per_q.append({"q": q, "n": len(groups), "max_cos": 0.0, "hits": 0})
            continue
        vecs = get_batch_embedding(texts, emb_model)
        sim = vecs @ vecs.T                      # 已归一化 → 内积 = 余弦
        mx, cnt = 0.0, 0
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                cos = float(sim[a][b])
                mx = max(mx, cos)
                if cos < FLOOR:
                    continue
                cnt += 1
                pairs.append({
                    "q": q, "i": i, "a": a, "b": b, "cos": round(cos, 4),
                    "same_title": groups[a]["title"] == groups[b]["title"],
                    "title_a": groups[a]["title"][:90],
                    "title_b": groups[b]["title"][:90],
                    "len_a": len(groups[a]["text"]),
                    "len_b": len(groups[b]["text"]),
                    "text_a": groups[a]["text"][:220],
                    "text_b": groups[b]["text"][:220],
                })
        per_q.append({"q": q, "n": len(groups), "max_cos": round(mx, 4), "hits": cnt})
        flag = "  <<< 有" if cnt else ""
        print(f"  [{i:2d}/{len(qs)}] 份={len(groups)} 最高余弦={mx:.3f} "
              f">=0.80 的对数={cnt}{flag}  {q[:34]}")

    pairs.sort(key=lambda p: -p["cos"])
    json.dump({"per_q": per_q, "pairs": pairs},
              open(BASE / "probes" / "_neardup.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- 汇总
    print("\n" + "=" * 78)
    print("  ★ 汇总")
    print("=" * 78)
    n_multi = [p for p in per_q if p["n"] >= 2]
    with_any = [p for p in per_q if p["hits"]]
    print(f"  有 ≥2 份资料的题：{len(n_multi)} / {len(per_q)}")
    print(f"  至少出现一对的题：{len(with_any)} / {len(n_multi)}"
          f"（{100.0 * len(with_any) / max(len(n_multi), 1):.0f}%）")
    print(f"  配对总数：{len(pairs)}  （含同标题的 {sum(1 for p in pairs if p['same_title'])} 对，"
          f"titles 不同的 {sum(1 for p in pairs if not p['same_title'])} 对）")

    for t in BUCKETS:
        sel = [p for p in pairs if p["cos"] >= t]
        diff = [p for p in sel if not p["same_title"]]
        qn = len({p["i"] for p in sel})
        waste = sum(p["len_b"] for p in diff)
        print(f"\n  余弦 >= {t:.2f}：{len(sel):3d} 对，涉及 {qn:2d} 题"
              f"｜其中标题不同的 {len(diff):2d} 对，白吃 {waste} 字")

    print("\n  ★ 标题不同、余弦最高的 12 对（人眼核对用）：")
    shown = 0
    for p in pairs:
        if p["same_title"]:
            continue
        print(f"\n  [{p['cos']:.3f}] 题{p['i']}  #{p['a']} vs #{p['b']}"
              f"  ({p['len_a']} 字 / {p['len_b']} 字)")
        print(f"    A: {_safe(p['title_a'])}")
        print(f"    B: {_safe(p['title_b'])}")
        print(f"    A文: {_safe(p['text_a'][:110])}")
        print(f"    B文: {_safe(p['text_b'][:110])}")
        shown += 1
        if shown >= 12:
            break
    if shown == 0:
        print("    （一对都没有 —— 这份观察**没复现**，别做去重）")
    print(f"\n  明细已存 {BASE / '_neardup.json'}")
    return 0


def _safe(t):
    return str(t).encode("gbk", errors="replace").decode("gbk")


if __name__ == "__main__":
    sys.exit(main())
