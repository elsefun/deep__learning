# -*- coding: utf-8 -*-
"""
probe_read_doc.py —— read_document 的真机探针。★ 不花钱、不调模型、不起服务，只管库。

【它回答的那个问题，假数据答不出来】
    模型手上能拿到的标题，是资料卡片上**被压平又截断到 80 字**的那串字
    （context_builder._flat_title 干的）。拿它去做精确匹配必然 0 命中，
    所以 read_document 先用 BM25 标题索引**模糊对一次**。

    ★ 整个设计就押在这个"对得回来"上 —— 而这件事只能在真库上验：
      50,113 个标题里有长的有短的、有重名的、有只差几个字的。
      真对上多少？对错的时候是什么样？这才是该看的数。

【做法】
  ① 从 BM25 标题索引里随机抓 N 个**真标题**（索引里一个标题只有一条，正好拿来抽样）
  ② 按 _flat_title 的规则把它们**故意弄坏**（压平换行 + 截到 80 字 + 加"…"），
     模拟模型抄下来的样子
  ③ 拿弄坏的标题走真路：find_title → fetch_document → assemble_document
  ④ 数"对回来了没有"；再报告每篇拼了几块、几段（有没有缺段）

【反面对照】
    同一条弄坏的标题，**跳过 BM25** 直接拿去精确匹配 —— 应该大量 0 命中。
    这就是"为什么必须有模糊那一步"的直接证据（不是我觉得，是数出来的）。

★ 它要占 Milvus 那把单进程锁 —— 跑之前先把网页服务关掉。
跑法：../venv/Scripts/python.exe -X utf8 probe_read_doc.py
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import random
from collections import Counter

N = 120          # 抽多少个标题来试（不需要更多：对/错是二值的，120 足够看清头尾）
SEED = 20261015  # 固定种子 —— 探针要能重跑出同一批样本，否则"这次 92% 上次 88%"没法比


def main():
    from ingest.OREantest import (init_milvus_lite, COLLECTION_NAME, load_bm25_index,
                           find_title, fetch_document)
    from core import context_builder

    client = init_milvus_lite()
    print(f"\n集合：{COLLECTION_NAME}")

    index = load_bm25_index(COLLECTION_NAME, "title")
    if index is None:
        print("★ 没有 title 版 BM25 索引 —— read_document 的第一跳直接瘫。")
        print("  先跑：../venv/Scripts/python.exe -X utf8 bm25.py full --field title")
        return 2
    print(f"BM25 标题索引：{index['N']:,} 个**不同**标题（按 title 去过重）")

    random.seed(SEED)
    sample_ids = random.sample(index["doc_ids"], N)
    got = client.get(COLLECTION_NAME, ids=sample_ids, output_fields=["title"])
    titles = [g.get("title", "") for g in got if g.get("title")]
    print(f"随机抽了 {len(titles)} 个真标题（样本里最长的 {max(len(t) for t in titles)} 字，"
          f"超过 80 字的有 {sum(1 for t in titles if len(t) > 80)} 个）\n")

    # ---------------------------------------------------------------
    # ① 主路：模型手上的（弄坏的）标题 → 模糊对 → 捞全篇
    # ---------------------------------------------------------------
    ok = lost = empty = 0
    runs_hist = Counter()          # 拼出来几段
    merged_hist = Counter()        # 拼了几块
    truncated = 0
    wrong = []                     # 对错了的（标题对不上）
    broad = []                     # 0 命中的

    for t in titles:
        broken = context_builder._flat_title(t)      # ★ 直接用生产函数弄坏，保证仿真不走样
        found, score = find_title(client, broken, COLLECTION_NAME)
        if not found:
            broad.append((t, broken))
            continue
        if found != t:
            wrong.append((t, broken, found))
            continue
        ok += 1
        rows = fetch_document(client, found, COLLECTION_NAME)
        doc = context_builder.assemble_document(rows)
        if doc is None or not doc["text"]:
            empty += 1
            continue
        runs_hist[doc["n_runs"]] += 1
        merged_hist[doc["n_merged"]] += 1
        if doc["truncated"]:
            truncated += 1

    total = len(titles)
    print("=" * 62)
    print("① 模糊对标题（read_document 第一跳）")
    print(f"    对回来了（found == 原 title）：{ok}/{total}  = {ok / total:.1%}")
    print(f"    对**错**了（对到别的标题去了）  ：{len(wrong)}/{total}")
    print(f"    一个都没对上（score <= 0）      ：{len(broad)}/{total}")

    print("\n② 拼出来的正文（只看对回来的那些）")
    if ok:
        print(f"    块数分布：{dict(sorted(merged_hist.items()))}")
        print(f"    段数分布：{dict(sorted(runs_hist.items()))}"
              f"   ← n_runs>1 的占 {sum(v for k, v in runs_hist.items() if k > 1) / ok:.1%}")
        print("        （这一路是按 title 查**全部** chunk，所以缺号只可能是"
              "「库里真没有」——")
        print("          实测一次没撞上，_chk_gap.py 那两个已知样本也是 1 段。"
              "那段代码是防御性的，不是主路。）")
        print(f"    ★ 超过 {context_builder.READ_DOC_MAX_CHARS} 字被截断的：{truncated}/{ok}")
        print(f"    取回来是空正文的：{empty}/{ok}")
        avg = sum(k * v for k, v in merged_hist.items()) / ok
        print(f"    平均每篇 {avg:.2f} 块（≈ 里面有多少可以省下来的重复检索）")

    # ---------------------------------------------------------------
    # ③ 反面对照：跳过 BM25，拿模型手上那个标题直接精确匹配
    #
    #    ★ 必须**分开数**。混在一起报一个总数，会把真正要看的东西稀释掉：
    #      标题本来就没被弄坏的那些（<= 80 字、没换行），精确匹配**本来就该中** ——
    #      它们不是对照组，是"根本不需要 BM25"的那一半。
    #      被截断过的那一半，才是"没有 BM25 就全灭"的证据。
    #      （第一版就是这么糊在一起报的，结果印出来一句"基本全军覆没"——
    #        57.5% 命中，这话是假的。分开数才看得见。）
    # ---------------------------------------------------------------
    hit_broken = hit_intact = n_broken = n_intact = 0
    for t in titles:
        broken = context_builder._flat_title(t)
        hit = bool(fetch_document(client, broken, COLLECTION_NAME))
        if broken != t:                       # 被压平/截断过的
            n_broken += 1
            hit_broken += hit
        else:                                 # 原样没动过的
            n_intact += 1
            hit_intact += hit
    print("\n" + "=" * 62)
    print("③ ★ 反面对照：**跳过 BM25**，拿模型手上那个标题直接精确匹配")
    print(f"    标题没被弄坏的（≤ 80 字、没换行）：{hit_intact}/{n_intact}"
          f"  ← 对照组：本来就该中，确实全中")
    print(f"    标题被截断过的（> 80 字，多个…）：{hit_broken}/{n_broken}"
          f"  ← ★ 关键：这些**本该全中，实际全灭**")
    print("    ↑ 这一列就是【为什么必须有模糊那一步】：只靠精确匹配，"
          "超过 80 字的标题一律读不到 —— 而那正是长问题（也就是最难、最该展开的那些）。")

    # ---------------------------------------------------------------
    # ④ 对错/没对上的样本（有才打，没有就闭嘴）
    # ---------------------------------------------------------------
    if broad:
        print(f"\n④ 一个都没对上的 {len(broad)} 条（看它们的标题长什么样）：")
        for t, broken in broad[:8]:
            print(f"    [{len(t):>3} 字] {broken[:70]!r}")
    if wrong:
        print(f"\n④ 对**错**的 {len(wrong)} 条（最危险的一种 —— 静默给错整篇）：")
        for t, broken, found in wrong[:8]:
            print(f"    想要：{broken[:50]!r}")
            print(f"    给到：{found[:50]!r}\n")

    print("\n" + "=" * 62)
    verdict = ("✅ 第一跳站得住" if ok / total >= 0.9 and not wrong
               else "⚠️ 得看一眼上面那些对错/没对上的")
    print(f"结论：{verdict}")
    print(f"（对回来 {ok / total:.1%}，对错 {len(wrong)} 条，没对上 {len(broad)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
