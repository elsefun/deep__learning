# -*- coding: utf-8 -*-
"""
sweep_bm25_pool.py —— 扫 `bm25_pool` 这个旋钮：补几条最划算？补料会不会伤到老题？

为什么单独写一个脚本，不直接在 eval_retrieval.py 里循环
--------------------------------------------------------
① **要量的是生产函数。** eval_retrieval.py 里那五条路是**照着生产逻辑重写了一遍**的
   （为了让五条路能并排对比、共享同一批已经召回好的向量）。它量 E 路时用的不是
   `OREantest.rerank_search`。而这个脚本**直接调生产函数** —— 量的是真家伙，
   不是它的仿制品。两者结果互相印证，谁也没白跑。
② **模型只加载一次。** 扫 5 个 N 值要跑 5 轮，而每轮光加载 bge + reranker 就要
   一分多钟（4GB 显存上更慢）。eval_retrieval.py 每次启动都重来。
③ **老 25 题不能被写脏。** 那个 CSV 是冻结的基线，扫旋钮不该碰它。

用法（在 Ocean_chat 目录下；要关掉网页，Milvus 单进程独占锁）
--------------------------------------------------------------
    python sweep_bm25_pool.py hard                 # 难题集，默认扫 0,5,10,20,50
    python sweep_bm25_pool.py old 0,10             # 老 25 题，只比"补料前后"（回归检查）
                                                   # old / base / 25 / "" 都指那套（引号容易被吞）
    python sweep_bm25_pool.py hard 0,10,20,40,60   # 自己指定 N

    第三个参数换索引：title（默认）还是 text（B1 当年那份）
    python sweep_bm25_pool.py hard 0,20 text       # ← 分辨"改建在 title 上"vs"只补料不投票"

判据（跟 eval_retrieval.py 的 E 路完全一致，只认难题集那两个口径）
---------------------------------------------------------------
    all@k    : 一组 gold **全部**进 top-k 才算命中 —— 多跳必须"拿全"，这是主角
    recall@k : top-k 里平均拿到几成 gold —— 看"拿了一半"的中间态
    hit@1    : 第一个 gold 排第 1 名的题数 —— 看排序质量
    ⚠️ all@1 在多 gold 题上恒为 0%（两个 gold 不可能都排第一）→ 本脚本不打印它。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 必须赶在 sentence_transformers 之前

import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # ★ 项目根（本文件住在 ingest/ 里）

from eval import eval_retrieval as ev  # 借它的尺子（find_gold_ranks / all_rank / …）
from eval.eval_retrieval import gold_idxs, load_gold_titles, find_gold_ranks, all_rank, recall_at


def main():
    tag = (sys.argv[1] if len(sys.argv) > 1 else "hard").strip().lower()
    # 旧 25 题在 EVAL_SETS 里的键是空串 —— PowerShell 传 `""` 有时会被吃掉，
    # 所以给几个别名，省得为了一个引号折腾。
    if tag in ("old", "base", "25"):
        tag = ""
    if tag not in ev.EVAL_SETS:
        print(f"未知评测集 {tag!r}。可选：" +
              "、".join(f"{k or '(留空)'} → {v[0]}" for k, v in ev.EVAL_SETS.items()))
        raise SystemExit(2)
    set_name = ev.EVAL_SETS[tag][0]

    ns = [0]
    if len(sys.argv) > 2:
        ns = [int(x) for x in sys.argv[2].split(",") if x.strip() != ""]
    else:
        ns = [0, 5, 10, 20, 50]

    # 第三个参数：补料用哪份索引。默认 title（复活赛版）。
    # 传 text 就跑 B1 当年那份（22 万 chunk）—— 用来分辨"建在 title 上"和
    # "只补料不投票"到底哪个才是提分的真原因（两个改动是一起上的）。
    field = (sys.argv[3] if len(sys.argv) > 3 else "title").strip() or "title"
    if field not in ("text", "title"):
        print(f"字段只能是 text 或 title，你给的是 {field!r}")
        raise SystemExit(2)

    # ---------- 读题 + 锚定 gold ----------
    rows = []
    for line in io.open(HERE / set_name, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    kb = json.load(io.open(ev.KB_JSON, encoding="utf-8"))
    for r in rows:
        r["gold_titles"] = load_gold_titles(gold_idxs(r), kb)
    n_gold = sum(len(r["gold_titles"]) for r in rows)
    print(f"评测集 {set_name}：{len(rows)} 题 / {n_gold} 个 gold"
          f"（{'单跳' if n_gold == len(rows) else '含多跳'}）")
    print(f"要扫的 bm25_pool = {ns}，补料索引 = [{field}]"
          f"（{'5万篇按标题去重' if field == 'title' else '22万 chunk 正文版，B1 当年那份'}）\n")

    # ---------- 模型只加载一次 ----------
    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, rerank_search)
    my_embedding = load_embedding()
    client = init_milvus_lite()
    collection_name = COLLECTION_NAME
    embs = get_batch_embedding([r["question"] for r in rows], my_embedding)

    # ---------- 逐个 N 值跑一遍全量题 ----------
    # 累加器：统计口径跟 eval_retrieval.py 一模一样，好对账
    results = {}
    details = {}
    for n in ns:
        stat = {"hit1": 0, "all3": 0, "all5": 0, "all8": 0,
                "rec3": 0.0, "rec5": 0.0, "rec8": 0.0}
        per = []
        for i, r in enumerate(rows):
            hits = rerank_search(client, collection_name, embs[i], r["question"],
                                 top_k=ev.TOP_K, bm25_pool=n, bm25_field=field)
            titles = [h["title"] for h in hits]
            sr, rr = find_gold_ranks(titles, r["gold_titles"])
            ar = all_rank(sr)
            per.append({"idx": r["gold_titles"] and gold_idxs(r)[0],
                        "sr": sr, "all": ar,
                        "rec": recall_at(sr, ev.TOP_K)})
            if sr and sr[0] == 1:
                stat["hit1"] += 1
            for k in (3, 5, 8):
                if ar is not None and ar <= k:
                    stat[f"all{k}"] += 1
                stat[f"rec{k}"] += recall_at(sr, k)
        results[n] = stat
        details[n] = per
        print(f"  bm25_pool={n:<3} 跑完")

    # ---------- 汇总表 ----------
    m = len(rows)
    print(f"\n{'='*92}")
    print(f"{'bm25_pool':>10} {'hit@1':>8} {'all@3':>8} {'all@5':>8} {'all@8':>8}"
          f" {'recall@3':>10} {'recall@5':>10} {'recall@8':>10}")
    print("-" * 92)
    for n in ns:
        s = results[n]
        star = "  ← 基线(D)" if n == 0 else ""
        print(f"{n:>10} {s['hit1']:>5}/{m:<3}{s['all3']:>4}/{m:<3}{s['all5']:>4}/{m:<3}"
              f"{s['all8']:>4}/{m:<3} {s['rec3']/m:>9.0%} {s['rec5']/m:>9.0%} {s['rec8']/m:>9.0%}{star}")

    # ---------- 相对基线：补料救回了谁、挤掉了谁 ----------
    # 判据同 eval_retrieval.py：多 gold 看"拿全名次"，单 gold 看第一个 gold 的名次。
    multi = n_gold > len(rows)
    def key(pr):
        return pr["all"] if multi else (pr["sr"][0] if pr["sr"] else None)

    base = details[ns[0]]
    print(f"\n判据：{'all_rank(拿全)' if multi else '第一个 gold 的名次'}"
          f" —— 基准是 bm25_pool={ns[0]}")
    for n in ns[1:]:
        won, lost = [], []
        for pb, px in zip(base, details[n]):
            kb_, kx = key(pb), key(px)
            if kb_ == kx:
                continue
            if kx is None:
                lost.append((px["idx"], "掉出top8"))
            elif kb_ is None:
                won.append((px["idx"], f"未拿全→@{kx}"))
            elif kx < kb_:
                won.append((px["idx"], f"{kb_}→{kx}"))
            else:
                lost.append((px["idx"], f"{kb_}→{kx}"))
        verdict = "✅ 只赚不赔" if won and not lost else \
                  ("❌ 只赔不赚，别用" if lost and not won else
                   ("⚠️ 有赚有赔，看净值" if won or lost else "＝ 毫无影响"))
        print(f"\n  bm25_pool={n} vs {ns[0]}：救回 {len(won)} / 挤掉 {len(lost)}   {verdict}")
        for idx, mv in won:
            print(f"    🎯 idx {idx}  {mv}")
        for idx, mv in lost:
            print(f"    ⚠️  idx {idx}  {mv}")

    print("\n看这张表决定 bm25_pool 取几：**先找 all@8 已经到顶的最小 N**——"
          "\n再大的 N 只是白花精排时间（池子越大 predict 越慢），一分钱不多赚。")


if __name__ == "__main__":
    main()
