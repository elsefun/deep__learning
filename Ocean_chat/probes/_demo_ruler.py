# -*- coding: utf-8 -*-
"""演示：拿**一句话**，把检索尺子量它的过程一步步摊开。

    （跑之前先关掉网页服务 —— Milvus-Lite 是单进程独占锁）
    ../venv/Scripts/python.exe -X utf8 _demo_ruler.py

★ 这不是一把新尺子，是"把尺子的中间步骤打印出来"。
  检索调的是生产函数 `rerank_search`；判名次调的是尺子自己的
  `eval_retrieval.find_gold_ranks` —— 一行新逻辑都没写。
  另写一份"看起来一样"的实现，量出来的数就跟尺子对不上（C1 买过这个教训）。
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
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LINE_NO = 1          # 拿评测集里第几题来演示

from eval import eval_retrieval as R

print("=" * 78)
print("尺子是怎么量一句话的")
print("=" * 78)

# ---------------------------------------------------------------- 第 1 步
rows = R.load_eval_set(R.EVAL_SET)
row = rows[LINE_NO - 1]
question = row["question"]
idx = R.gold_idxs(row)[0]

print(f"\n【第 1 步】挑一句话（评测集 {R.EVAL_SET.name} 的第 {LINE_NO} 题）")
print(f"   {question}")
print(f"   ★ 这句话不是随便写的 —— 出题时它锚定在原始语料第 {idx} 行")

# ---------------------------------------------------------------- 第 2 步
kb = json.load(io.open(R.KB_JSON, encoding="utf-8"))
gold_title = R.load_gold_title(idx, kb)

print(f"\n【第 2 步】去语料第 {idx} 行，取出这题的「标准答案」长什么样")
print(f"   gold_title = {gold_title}")
print("   ↑ 就是那一行问答**自己的原问题文本**。检索结果里出现它 = 这题算对。")
print("   注意它跟上面的提问**不是同一句话**（用词不一样）—— 所以判对错不能靠人眼扫，")
print("   得靠一段文本相似度阈值（R.RELAX_SIM）。")

# ---------------------------------------------------------------- 第 3 步
print("\n【第 3 步】检索 —— 跑的是**线上那条生产路径**（两路各召回 30 → 精排 → 取前 8）")
print("   加载 bge 向量 + bge-reranker …（只加载这两个，不加载 Qwen 生成模型）")

from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                       COLLECTION_NAME, rerank_search)

emb_model = load_embedding()
client = init_milvus_lite()

reranker = None
try:
    import torch
    from sentence_transformers import CrossEncoder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3",
                            cache_folder=str(R.RERANK_CACHE), max_length=512, device=dev)
    print(f"   reranker 已加载（{dev}）")
except Exception as e:
    print(f"   ⚠️ reranker 加载失败，这次只能看到向量路：{e!r}")

emb = get_batch_embedding([question], emb_model)[0]
hits = rerank_search(client, COLLECTION_NAME, emb, question,
                     top_k=R.TOP_K, recall=R.RECALL, reranker=reranker,
                     bm25_pool=0)     # ★ 0 = 跟尺子 D 路**完全一致**（线上多补 10 条 BM25）

titles = [h["title"] for h in hits]
strict_ranks, relaxed_ranks = R.find_gold_ranks(titles, [gold_title])
rank = strict_ranks[0]

print(f"\n   检索给出 {len(hits)} 份（按分数降序）：")
for i, h in enumerate(hits, 1):
    hit_mark = ""
    if h["title"] == gold_title:
        hit_mark = "   ← ★★★ 就是它，gold 在这儿"
    elif rank is None and R.text_similarity(h["title"], gold_title) >= R.RELAX_SIM:
        hit_mark = "   ← ★★ 用词不同但基本是它（宽松口径才算命中）"
    print(f"     {i}. {h['score']:7.4f}  {h['title'][:58]}{hit_mark}")

# ---------------------------------------------------------------- 第 4 步
print(f"\n【第 4 步】数 gold 出现在第几名（调的是尺子自己的 find_gold_ranks）")
if rank is None:
    print("   strict 名次 = 没进前 8")
    print("   → 这题 hit@1 ✗ / hit@3 ✗ / hit@8 ✗")
else:
    print(f"   strict 名次 = {rank}")
    print(f"   → 这题 hit@1 {'✓' if rank <= 1 else '✗'}"
          f" / hit@3 {'✓' if rank <= 3 else '✗'}"
          f" / hit@8 {'✓' if rank <= 8 else '✗'}")
    if rank > 1:
        print(f"   ★ 注意：这道题 hit@1 不中，但 hit@3 中 —— 三个指标不是一回事，")
        print("     同一个「名次」喂给三个阈值，答案可以不同。")

# ---------------------------------------------------------------- 第 5 步
print("\n【第 5 步】25 题都这么数一遍，加起来就是那把尺子的读数")
csv_path = HERE / "eval" / "eval_result_retrieval.csv"
if csv_path.exists():
    with io.open(csv_path, encoding="utf-8-sig", newline="") as f:
        recs = list(csv.DictReader(f))

    def as_rank(v):
        return int(v) if v.strip() else None

    ranks = [as_rank(r["rerank_strict"]) for r in recs]
    n = len(ranks)
    h1 = sum(1 for r in ranks if r is not None and r <= 1)
    h3 = sum(1 for r in ranks if r is not None and r <= 3)
    h8 = sum(1 for r in ranks if r is not None and r <= 8)

    print(f"   （直接读上次跑全量落下的 {csv_path.name}，共 {n} 题，不重跑）")
    print(f"     hit@1 = {h1}/{n} = {h1 / n:.0%}"
          f"    hit@3 = {h3}/{n} = {h3 / n:.0%}"
          f"    hit@8 = {h8}/{n} = {h8 / n:.0%}")
    miss = [(r["idx"], r["rerank_strict"], r["question"]) for r in recs
            if as_rank(r["rerank_strict"]) is None or as_rank(r["rerank_strict"]) > 1]
    print(f"\n   ★ 没排第 1 的题（{len(miss)} 道）—— 尺子的读数**全是它们决定的**：")
    for i, s, q in miss:
        print(f"     idx={i:<6} 名次={s:>4}  {q[:44]}")
    print(f"   {n} 题里 {n - len(miss)} 道第 1 名 → 这就是 96% 那个数的全部来源。")
else:
    print(f"   没找到 {csv_path.name} —— 先跑一次全量：python eval_retrieval.py")

print("\n" + "=" * 78)
