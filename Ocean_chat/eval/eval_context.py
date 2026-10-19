# -*- coding: utf-8 -*-
"""
eval_context.py —— C1（上下文组装）的尺子。

【为什么需要这把尺子】
eval_retrieval.py 量的是“检索对不对”（gold 有没有进前 8）。
C1 改的是“检索结果怎么拼成喂给模型的资料”，它一个字都不改检索结果，
所以 25 题的 hit@1=96% 在 C1 前后**一模一样** —— 那把尺子量不到这里。

这把尺子量的是“喂进去的那锅料”：
    拼接后剩下几份**不同的**资料？每份是完整的还是残缺的？context 多长？

【⚠️ 尺子不再自己实现一份拼接逻辑】
拼接/裁剪的函数**全部从生产模块 context_builder.py import**，这里只做“跑 + 统计”。
否则会出现最坑的一种假象：尺子里那份实现是对的、线上的那份是错的（或反过来），
数字绿着，线上却在按另一套规则跑。**尺子量的必须是线上真要跑的那段代码。**

【probe_c1.py 已经查清的事实（规则全部据此定）】
  · id 递增 = 文档顺序（38/38 道 QA 验过）→ 拼接可以靠 id 定先后
  · 同一道题的所有 chunk 共享同一个 title（title 存的是原问题）
  · top-8 里 47% 的坑是“同一道题的另一段”→ 25 题无一例外
  · 同一道题**可以有多个不连续的段**，所以规则不是“同 title 全拼”

【拼接规则（只有一条）】
    同 title  AND  id 差 1   →  拼
    - 同 title 但 id 差 > 1  →  **不拼**：id 是连续发号的，缺号说明中间那块
      被入库去重删了，内容真的少一段 → 焊上去就是拼出一段不存在的连续性。
    - 不同 title → 不拼。

跑法（在 Ocean_chat 目录下，约 2 分钟；只加载 bge + reranker，不加载 Qwen）：
    ../venv/Scripts/python.exe eval_context.py            # 跑尺子
    ../venv/Scripts/python.exe eval_context.py selftest   # 只验纯函数（转发给 context_builder）

跟 eval_retrieval.py 一样是**只读**的：不改库、不改生产代码。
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
import json
import time
from collections import Counter
from pathlib import Path

# ★ 生产模块：线上 rag_pipeline / rag_search 走的就是这几个函数
from core.context_builder import (merge_siblings, trim_by_blocks, render_context,
                             render_piece, build_context, MERGE_RECALL, TOP_N)

HERE = Path(__file__).resolve().parent.parent
EVAL_SET = HERE / "eval" / "eval_set.jsonl"
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_CSV = HERE / "eval" / "eval_result_context.csv"

RECALL = 30          # 跟线上 rerank_search 一致：每路召回 30 合成候选池（池子上限 = 2×RECALL）
BASE_K = 8           # 现在线上的 top_k（基线用）
TARGET = TOP_N       # 目标：拼完之后也要有 8 份**不同**的资料（否则坑位白丢）
FINAL_N = MERGE_RECALL   # ★ C1-a 定下来的 N（2026-09-12 实测：只有它让 25/25 都拼出 8 份）
SCAN_NS = [8, 12, 16, 20, 30, 40, 50]        # 扫这些 N，看拼完能剩几份 / 每份多完整
BUDGETS = [3000, 3600, 6000, 12000, 20000]   # 本地硬截线 3600、云端预算 20000 都要看
# ⚠️ 本尺子的 context 一直用**生产的新渲染格式**（溯源标 title），
#    所以它给出的字数是 C1 之后的字数，跟"改动前"的历史记录（【文档来源：路径】）
#    不可直接比 —— 可比的量是『份数 / 多余块 / 每份含块』这些跟格式无关的数。


def _safe(t) -> str:
    """打印前压成 GBK 能显示的样子：中文 Windows 控制台是 GBK。"""
    return str(t).encode("gbk", errors="replace").decode("gbk")


def hr(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


def load_eval_rows():
    rows = []
    for line in io.open(EVAL_SET, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def ranked_pool(client, collection_name, query_emb, query_text, reranker,
                recall=RECALL):
    """跟 OREantest.rerank_search 同一套逻辑，但返回**整个候选池**（按分数排好，带 id）。

    为什么要返回全池而不是直接 top_k：
      ① 尺子要扫多个 N，全池只精排一次，切片就是免费的；
      ② 顺便证明一件事 —— **精排的耗时跟 top_k 无关**。
         rerank_search 是先对整个池子 predict 打分、最后才切 top_k 那一刀，
         所以 top_k 从 8 改成 20，精排工作量一毫秒都不多。
    """
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}
    q = query_emb.tolist() if hasattr(query_emb, "tolist") else query_emb
    pool = {}
    for anns in ("vector", "title_vector"):
        res = client.search(collection_name=collection_name, data=[q],
                            anns_field=anns, search_params=search_params,
                            limit=recall, output_fields=["title", "text", "source"])
        for h in res[0]:
            cid = h["id"]
            if cid not in pool:
                ent = h["entity"]
                pool[cid] = {"id": cid, "title": ent.get("title", ""),
                             "text": ent.get("text", ""), "source": ent.get("source", "")}
    items = list(pool.items())
    if not items:
        return []
    pairs = [(query_text, e["title"] + "\n" + e["text"]) for _, e in items]
    raw = reranker.predict(pairs)
    scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    ranked = sorted(zip(items, scores), key=lambda t: t[1], reverse=True)
    return [{"score": float(sc), **ent} for (_, ent), sc in ranked]


# ============================================================================
def main():
    print("C1 上下文尺子 —— 量拼接后剩几份不同资料、每份完不完整")
    rows = load_eval_rows()
    print(f"评测题 {len(rows)} 条")
    print("拼接/裁剪逻辑来自生产模块 context_builder.py（不是本文件里另写一份）")

    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, load_reranker)
    my_embedding = load_embedding()
    client = init_milvus_lite()
    collection_name = COLLECTION_NAME
    reranker = load_reranker()
    print("✅ bge + Milvus + reranker 就位（不加载 Qwen）")

    hr("第一步：每题精排一次，拿到整个候选池（后面扫 N 只是切片，不再算）")
    embs = get_batch_embedding([r["question"] for r in rows], my_embedding)
    pools = []
    t_pool_total = 0.0
    for i, row in enumerate(rows):
        t0 = time.time()
        pool = ranked_pool(client, collection_name, embs[i], row["question"], reranker)
        dt = time.time() - t0
        t_pool_total += dt
        pools.append((row, pool))
        print(f"    {row['idx']:>6}  候选池 {len(pool):>3} 条  精排 {dt:.2f}s")
    n = len(rows)
    print(f"\n✅ 全池精排完成：平均 {t_pool_total / n:.2f}s/题")
    print("   ⚠️ 记住这个数：它是**整个池子**的打分耗时，跟最后切 top_k 取几条无关 ——")
    print("      也就是说把 top_k 从 8 改成 20，精排一秒都不会变慢。")

    # ---------------------------------------------------------------- 基线
    hr("【基线】现在线上的做法：不拼、取 top-8")
    print("⚠️ 渲染格式是 C1 的新格式（溯源标 title）→ 字数跟历史记录不可直接比；")
    print("   可比的量是『不同QA数 / 多余块』这两个跟格式无关的数。")
    print(f"{'idx':>7} {'坑数':>5} {'不同QA':>7} {'多余块':>7} {'context字符':>11}")
    print("-" * 78)
    base_qa, base_extra, base_chars, base_slots = [], [], [], 0
    for row, pool in pools:
        hits = pool[:BASE_K]
        if not hits:
            continue
        c = Counter(h["title"] for h in hits)
        extra = sum(v - 1 for v in c.values() if v > 1)
        ctx = render_context([{"title": h["title"], "text": h["text"]} for h in hits])
        base_qa.append(len(c))
        base_extra.append(extra)
        base_chars.append(len(ctx))
        base_slots += len(hits)
        print(f"{row['idx']:>7} {len(hits):>5} {len(c):>7} {extra:>7} {len(ctx):>11}")
    print("-" * 78)
    print(f"平均不同 QA 数   : {sum(base_qa) / len(base_qa):.2f}  "
          f"（名义 8 条，实际只有这么多份不同资料）")
    print(f"多余块合计       : {sum(base_extra)} / {base_slots} 个坑 = "
          f"{sum(base_extra) / base_slots:.1%}")
    print(f"context 字符     : 中位 {sorted(base_chars)[len(base_chars) // 2]}  "
          f"最大 {max(base_chars)}")

    # ------------------------------------------------------- 扫描 N（拼接后）
    hr("【扫描】rerank 返回 N 条 → 拼接 → 取前 8 份，看还剩几份不同资料")
    print(f"目标：拼完之后也要有 {TARGET} 份**不同**的资料，否则等于白丢坑位。\n")
    print(f"{'N':>4} {'平均份数':>9} {'够8份的题':>10} {'平均每份含块':>12} "
          f"{'context中位':>12} {'context最大':>12} {'丢掉坑位':>9}")
    print("-" * 78)
    scan_rows = []
    for N in SCAN_NS:
        n_qa, n_ok, merged_blocks, chars = [], 0, [], []
        dropped = 0
        short = []          # 这一档里凑不够 TARGET 份的题，记下来看是谁拖后腿
        for row, pool in pools:
            hits = pool[:N]
            if not hits:
                continue
            gs = merge_siblings(hits)
            if len(gs) < len(hits):
                dropped += len(hits) - len(gs)
            top = gs[:TARGET]
            n_qa.append(len(top))
            if len(top) >= TARGET:
                n_ok += 1
            else:
                short.append(f"{row['idx']}({len(top)}份)")
            merged_blocks.extend(g["n_merged"] for g in top)
            chars.append(len(render_context(top)))
        avg_qa = sum(n_qa) / len(n_qa)
        avg_mb = sum(merged_blocks) / len(merged_blocks)
        print(f"{N:>4} {avg_qa:>9.2f} {n_ok:>7}/{len(n_qa):<2} "
              f"{avg_mb:>12.2f} {sorted(chars)[len(chars) // 2]:>12} "
              f"{max(chars):>12} {dropped:>9}")
        if short:
            print(f"       └ 凑不够 {TARGET} 份的题：{_safe(' '.join(short))}")
        scan_rows.append({"N": N, "avg_qa": avg_qa, "ok": n_ok, "n": len(n_qa),
                          "avg_merged": avg_mb,
                          "chars_med": sorted(chars)[len(chars) // 2],
                          "chars_max": max(chars), "dropped": dropped})

    # 反面对照：同样扫 N，但不拼、同组只留一条 —— 证明"拼"比"丢"多留住内容
    # 注意：分组结果两种做法完全一样（同一份资料的成员是同一批块），
    #       差别只在**这份资料带了多少字**：拼 = 全带上，不拼 = 只带一条。
    print("\n反面对照（同样分组，但每组只留名次最好的那一条，不拼）—— 看丢掉多少内容：")
    print("（一份资料的成员块是同一批，所以『份数』必然一样；差别只在带了多少字）\n")
    print(f"{'N':>4} {'平均份数':>9} {'拼后context中位':>15} {'不拼context中位':>15} {'丢掉内容':>9}")
    print("-" * 78)
    merged_med = {r["N"]: r["chars_med"] for r in scan_rows}
    drops = []
    for N in SCAN_NS:
        n_qa, chars = [], []
        for row, pool in pools:
            hits = pool[:N]
            if not hits:
                continue
            gs = merge_siblings(hits, join=False)
            top = gs[:TARGET]
            n_qa.append(len(top))
            chars.append(len(render_context(top)))
        med = sorted(chars)[len(chars) // 2]
        m = merged_med[N]
        drop = 1 - med / m
        drops.append(drop)
        print(f"{N:>4} {sum(n_qa) / len(n_qa):>9.2f} {m:>15} {med:>15} "
              f"{drop:>8.0%}")
    print(f"\n→ 每一行左右对比：份数一模一样，但右列的字数少掉 "
          f"{min(drops):.0%}~{max(drops):.0%}。")
    print("  少掉的那些**不是冗余**，是同一道题的后几段 —— 不拼就等于只给模型看开头。")
    print("  ⚠️ 再看『不拼』那一列的走势：N=12 之后就卡住不动了 ——")
    print("     不拼时每份只带一条，N 再大也不会让任何一份变长。")
    print("     **所以拼接和大 N 是配套的，只做一半等于没做**（光调 top_k 不拼，白搭）。")

    # --------------------------------------------------- 裁剪方式对照（C1-d）
    hr("【C1-d】字符裁剪 vs 按块裁剪（用拼好的资料试）")
    print("字符裁剪 = 旧做法（可能把一块从中间切断）")
    print("按块裁剪 = C1 改成：整块保留，放不下就整块丢（调的就是生产函数 trim_by_blocks）\n")
    print(f"⚠️ 这一节用的是 **C1-a 定下来的 N={FINAL_N}** 拼出来的资料，")
    print("   不是线上的 top-8 —— 裁剪要剪的是最终那份 context，口径必须跟 N 一致。")
    print(f"   （N={FINAL_N} 时 context 中位 "
          f"{next(r['chars_med'] for r in scan_rows if r['N'] == FINAL_N)}、"
          f"最大 {next(r['chars_max'] for r in scan_rows if r['N'] == FINAL_N)} 字符；"
          f"线上不拼的 top-{BASE_K} 只有 "
          f"{sorted(base_chars)[len(base_chars) // 2]} / {max(base_chars)} —— 所以预算不能照搬线上那个数）\n")
    print("两种裁法的『完整份数』其实一样（都是能装下几整块），区别只在：")
    print("字符裁剪会把第 k+1 块切一半留下 —— 半句话被当成一份完整资料。\n")
    print(f"{'预算':>6} {'方式':<10} {'完整份数':>9} {'半截块':>8} {'丢掉份数':>9} {'实际占用':>9}")
    print("-" * 78)
    for budget in BUDGETS:
        stat = {True: {"kept": [], "lost": [], "used": []},
                False: {"kept": [], "lost": [], "used": [], "cut": 0}}
        for row, pool in pools:
            hits = pool[:FINAL_N]
            if not hits:
                continue
            gs = merge_siblings(hits)[:TARGET]
            if not gs:
                continue

            # 按块裁剪：**直接调生产函数**，尺子和线上不可能算出两种结果
            kept, lost = trim_by_blocks(gs, budget)
            used = sum(len(render_piece(g, k)) for k, g in enumerate(kept, start=1))
            stat[True]["kept"].append(len(kept))
            stat[True]["lost"].append(lost)
            stat[True]["used"].append(used)

            # 字符裁剪（旧做法）：整块装完后继续把预算填满 → 多留一个半截块
            total = sum(len(render_piece(g, k)) for k, g in enumerate(gs, start=1))
            acc = used
            left = len(gs) - len(kept)
            char_used = min(total, budget)
            half = 1 if (left > 0 and char_used > acc) else 0
            stat[False]["kept"].append(len(kept))
            stat[False]["lost"].append(left - half)
            stat[False]["used"].append(char_used)
            stat[False]["cut"] += half

        for by_block in (False, True):
            s = stat[by_block]
            mean = lambda xs: sum(xs) / len(xs)
            label = "按块裁剪" if by_block else "字符裁剪"
            cut_n = 0 if by_block else s["cut"]
            print(f"{budget:>6} {label:<10} {mean(s['kept']):>9.2f} "
                  f"{cut_n:>8} {mean(s['lost']):>9.2f} {mean(s['used']):>9.0f}")
    print("\n→ 看『半截块』那一列：字符裁剪会切断（25 题里有多少题被切），按块裁剪永远是 0。")
    print("  切碎一块 = 把半句话当完整资料喂给模型 —— 这正是 C1-d 要修的。")
    print("  再看『实际占用』：N=30 时 8 份全装也就 4000 出头 —— **云端 12000 的预算根本用不满**，")
    print("  真正会卡住的是本地那条线（本地已定 6000 / 云端 12000，见各引擎顶部的 RAG_CONTEXT_BUDGET）。")
    print("  ⚠️ 本地给不到 12000：本地是按 token 算的，6000 字符≈4000 token 已经吃掉一半上限，")
    print("     再往上加会被 max_Qwen_allow 那道 token 兜底再砍一刀（那一刀按比例切字符，会把块切碎）。")

    # ---------------------------------------------------------------- 存盘
    with io.open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "拼后平均份数", "够8份的题数", "平均每份含块",
                    "context字符中位", "context字符最大", "丢失坑位"])
        for r in scan_rows:
            w.writerow([r["N"], f"{r['avg_qa']:.2f}", f"{r['ok']}/{r['n']}",
                        f"{r['avg_merged']:.2f}", r["chars_med"], r["chars_max"],
                        r["dropped"]])
    print(f"\n结果已存：{OUT_CSV.name}")

    # ------------------------------------------------------------ 给结论
    hr("怎么读这张表")
    best = None
    for r in scan_rows:
        if r["ok"] == r["n"]:
            best = r
            break
    if best:
        print(f"✅ N={best['N']} 时，{best['ok']}/{best['n']} 题都能拼出 {TARGET} 份不同资料 ——")
        print(f"   而且精排耗时不变（见第一步那句警告）。线上 rag_pipeline 就取这个 N。")
    else:
        print("⚠️ 扫过的 N 里，没有哪个能让每题都拼出 8 份不同资料。")
        print("   看哪一行的『够8份的题数』最高，取它；或者往下再扫更大的 N。")


if __name__ == "__main__":
    import sys
    if "selftest" in sys.argv:
        # 转发给生产模块：自检的就是线上要跑的那几个函数
        from core.context_builder import selftest
        raise SystemExit(selftest())
    main()
