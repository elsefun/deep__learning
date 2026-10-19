# -*- coding: utf-8 -*-
"""D1-c 筛矿：把挖出来的链式候选，用**检索事实**筛一遍。

【为什么必须有这一步】
    _mine_chain.py 挖的是"词面上像链"的素材，它证明不了"这题单跳做不到"。
    ★ 单跳做不到，才是多跳题的定义。所以拿线上那条检索路真跑一遍，看两件事：

      第一跳：拿 A 的问题去检索  →  **A 必须进 top-8**（够得着，第一跳不白问）
      第二跳：拿 T 去检索        →  **B 必须进 top-8**（链真的能接上）
      反面对照：A 的问题的 top-8 里  **B 必须不在** ← ★ 这一条是两个都会做，
                但**B 在里面 = 一次检索就拿全了 = 这题测不出多跳**，直接淘汰。

    ⚠️ 已知近似：第一跳用的是 A 的**标题原文**当查询。真人提问不会一字不差，
       所以这是"最好的情况"——如果连这样 B 都进了 top-8，那这题一定不行；
       反过来通过了，也不保证真人措辞下一定不行（那要靠成题后再复验一次）。

    ★ 要占 Milvus 单进程锁 —— 跑之前关掉网页。
用法：
    ../venv/Scripts/python.exe -X utf8 _screen_chain.py
产物：
    data/_chain_screen.json   （过了筛的对）
    _chain_screen.txt         （给人读的）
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
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

CAND = HERE / "data" / "_mine_chain.json"
KB_PATH = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_JSON = HERE / "data" / "_chain_screen.json"
OUT_TXT = HERE / "logs" / "_chain_screen.txt"
TOP_K = 8
RECALL = 30
BM25_POOL = 10          # 跟线上一致（BM25_POOL_PROD）
MAX_PASS = 45           # ★ 攒够这么多对就收工，不必把 LIMIT 跑完
LIMIT = 500             # ★ 只跑分数最高的前 N 条。
                        #   全量 2643 条要一个多小时 —— 但我只要十几道题，
                        #   入选的必然是高分段，低分段跑完也是白跑。
                        #   砍到 500 之后几十秒出一批，不够再加。
CN_ONLY = True          # ★ 只要中文入口。D1-b 已查明：剩下那些英文题的失败
                        #   是"英文检索差"，不是"多跳难" —— 再出一批英文题
                        #   就是在测错的东西。中文题才是这次要的。


def main():
    cands = json.load(io.open(CAND, encoding="utf-8"))
    kb = json.load(io.open(KB_PATH, encoding="utf-8"))

    # 同一个 A 只留一条（A 是入口，一个入口出一道题就够）
    seen, uniq = set(), []
    for c in cands:
        if c["a"] in seen:
            continue
        seen.add(c["a"])
        uniq.append(c)
    print(f"候选 {len(cands)} 对 → 按入口 A 去重 {len(uniq)} 条")

    if CN_ONLY:
        uniq = [c for c in uniq
                if sum(1 for ch in kb[c["a"]]["conversations"][0]["value"]
                       if "一" <= ch <= "鿿")
                / max(1, len(kb[c["a"]]["conversations"][0]["value"])) > 0.5]
        print(f"只要中文入口 → {len(uniq)} 条")
    lim = LIMIT
    if len(sys.argv) > 1:
        lim = int(sys.argv[1])       # 命令行给个数就能先小跑一把，量单条成本
    uniq = uniq[:lim]
    print(f"取分数最高的前 {len(uniq)} 条去验（candidates 已按分数降序）", flush=True)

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
    print(f"reranker 已加载（{dev}）。开始逐条检索 —— 预计十几分钟，别催。")

    t0 = time.time()
    rows = []
    for i, c in enumerate(uniq):
        a, b, t = c["a"], c["b"], c["term"]
        qa = kb[a]["conversations"][0]["value"].strip()
        ta = kb[a]["conversations"][0]["value"].strip()
        tb = kb[b]["conversations"][0]["value"].strip()

        emb = get_batch_embedding([qa], emb_model)[0]
        try:
            hits = rerank_search(client, COLLECTION_NAME, emb, qa, top_k=TOP_K,
                                 recall=RECALL, reranker=reranker, bm25_pool=BM25_POOL)
        except Exception as e:
            print(f"  [{i}] 检索失败：{e!r}")
            continue
        got = [h["title"] for h in hits]

        a_rank = got.index(ta) + 1 if ta in got else None
        b_rank = got.index(tb) + 1 if tb in got else None

        # ★ 第二跳**只在还有戏的时候跑** —— 第一跳就没够着、或者 B 已经在 top-8 里的，
        #   这一对已经淘汰了，再花一次检索纯属浪费（那是一半的时间）。
        b_rank2 = None
        if a_rank is not None and b_rank is None:
            emb2 = get_batch_embedding([t], emb_model)[0]
            try:
                hits2 = rerank_search(client, COLLECTION_NAME, emb2, t, top_k=TOP_K,
                                      recall=RECALL, reranker=reranker, bm25_pool=BM25_POOL)
            except Exception:
                hits2 = []
            got2 = [h["title"] for h in hits2]
            b_rank2 = got2.index(tb) + 1 if tb in got2 else None

        rows.append({"a": a, "b": b, "term": t, "df": c["df"],
                     "title_sim": c["title_sim"], "shared": c.get("shared", []),
                     "a_rank": a_rank, "b_rank": b_rank, "b_rank_via_term": b_rank2})

        # ★ 够了就停。已经按分数从高到低在跑，先过的就是最像样的那批；
        #   把 400 条全跑完要半小时，而低分段根本进不了选题 —— 那半小时是白等的。
        n_pass = sum(1 for r in rows
                     if r["a_rank"] is not None and r["b_rank"] is None
                     and r["b_rank_via_term"] is not None)
        if n_pass >= MAX_PASS:
            print(f"  已攒够 {n_pass} 对，在第 {i + 1} 条收工（后面的分更低，用不上）",
                  flush=True)
            break

        if (i + 1) % 10 == 0 or i == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(uniq)}  已用 {el:.0f}s  "
                  f"单条 {el / (i + 1):.2f}s  预计总 {el / (i + 1) * len(uniq) / 60:.1f}min",
                  flush=True)

    # ---- 筛：第一跳够得着 AND 第二跳接得上 AND 单跳拿不到 B ----
    passed = [r for r in rows
              if r["a_rank"] is not None            # A 进 top-8
              and r["b_rank"] is None               # ★ B 不进 top-8 —— 单跳拿不到
              and r["b_rank_via_term"] is not None] # 拿 T 查得到 B
    # 分类计数，看清每一道筛子砍掉多少
    n = len(rows)
    print("\n" + "=" * 66)
    print(f"总 {n} 条：")
    print(f"  A 进 top-8（第一跳够得着）        : {sum(1 for r in rows if r['a_rank'] is not None)}")
    print(f"  ★ B 也进 top-8（单跳就拿全 → 淘汰）: {sum(1 for r in rows if r['b_rank'] is not None)}")
    print(f"  拿 T 查得到 B（链接得上）         : {sum(1 for r in rows if r['b_rank_via_term'] is not None)}")
    print(f"  ★★ 三条同时成立（可用）           : {len(passed)}")
    print("=" * 66)

    OUT_JSON.write_text(json.dumps(passed, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [f"# 过了机器筛的链式题素材：{len(passed)} 对",
             "#",
             "# 每对都满足三条（机器量的，不靠我说）：",
             "#   ① 拿 A 的问题检索，A 在 top-8   （第一跳够得着）",
             "#   ② 拿 A 的问题检索，B **不在**   ★ 单跳拿不到答案的另一半",
             "#   ③ 拿 T 检索，B 在 top-8         （读完 A 知道 T 之后，一步就跳得到）",
             ""]
    for i, r in enumerate(passed, 1):
        a, b, t = r["a"], r["b"], r["term"]
        av = kb[a]["conversations"][1]["value"]
        pos = av.find(t)
        lines.append(f"== {i}. T=「{t}」  A.{a} 排 {r['a_rank']}  B.{b} 单跳第 {r['b_rank']} 拿T查第 {r['b_rank_via_term']} ==")
        lines.append(f"   第一跳问句(≈A标题): {kb[a]['conversations'][0]['value'][:70]}")
        lines.append(f"   A 正文里的 T 处   : …{av[max(0, pos - 45):pos + 60].replace(chr(10), ' ')}…")
        lines.append(f"   第二跳问句(≈B标题): {kb[b]['conversations'][0]['value'][:70]}")
        lines.append(f"   B 答案开头        : {kb[b]['conversations'][1]['value'][:110].replace(chr(10), ' ')}")
        lines.append("")
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT_TXT.name}")


if __name__ == "__main__":
    main()
