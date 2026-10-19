# -*- coding: utf-8 -*-
"""
probe_c1.py —— C1（跨 chunk 拼接 / 溯源 / token 预算）开工前的五个前置探查。

C1 要动的只有 main_web.rag_pipeline 里拼 context_text 那九行。但动手之前
有五件事"代码读着像是对的、但从没实测过"，它们直接决定 C1 该怎么写：

  ① id 递增到底等不等于文档顺序？
     schema 里 id 是 auto_id=True，插入顺序是先 doc 后 chunk，读着应该递增 ——
     但预处理做了很多（去重跳号、超长块拆分后补标题行），没人验证过。
     这条是拼接的地基：错了后面全白做。
     验法：把一个 QA 的全部 chunk 按 id 排好，逐个去原始语料里找位置，
           要求"后一个块一定出现在前一个块之后"。对得上 → id 顺序 = 文档顺序。

  ② source 里到底是什么？
     预期是 JSONLoader 给的文件路径（对用户零信息量）→ 溯源要改标 title。

  ③ 现在的 top-8 里有多少对"兄弟块"（同一 QA 的不同 chunk）？
     ★ 这条最要紧：拼接的前提是同源多块同时进了 top-8。
       如果精排把兄弟块都压掉了，一份都拼不上 → C1-a 直接不做，别写空转代码。
       （反直觉的风险：精排越准，兄弟块越少，可拼的料越少。）

  ④ 同一个 QA 一共有几个 chunk？
     决定"拼接的上限"能拼回来多少；顺便验证 OREantest 里没有先例的
     client.query 在 Milvus-Lite 上到底能不能跑。

  ⑤ 现在的 context 有多长？
     给 C1-d 的 token 预算定标尺 —— 现在本地那句 rag_context[:3600] 到底切掉了多少。

跑法（在 Ocean_chat 目录下，约 2 分钟；只加载 bge + reranker，不加载 Qwen）：
    ../venv/Scripts/python.exe probe_c1.py

性质：一次性诊断脚本，跟 diag_miss.py 一样，用完就不必维护。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线，跟 eval_retrieval 一致

import io
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
EVAL_SET = HERE / "eval" / "eval_set.jsonl"
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"

# 跟线上/eval_retrieval 保持同一套口径，量出来的才是真实行为
TOP_K = 8         # 线上 main_web 的 limit
RECALL = 30       # B2 精排的候选池深度
MAX_CHUNK_ROWS = 1000   # 单个 QA 最多捞几个 chunk（正常不超过 20，留足余量）


def _safe(t) -> str:
    """打印前压成 GBK 能显示的样子：中文 Windows 控制台是 GBK，
    标题里夹一个 emoji 就会抛 UnicodeEncodeError，把"探查"变成"崩了"。"""
    return str(t).encode("gbk", errors="replace").decode("gbk")


def hr(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


def esc(s: str) -> str:
    """把字符串塞进 Milvus 的 filter 表达式前先转义，免得标题里带引号把语句拆了。"""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def load_eval_rows():
    """读评测题：每行 {idx, lang, topic, question}。"""
    rows = []
    for line in io.open(EVAL_SET, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def build_corpus_map(kb):
    """把原始语料读成 {原问题: 完整回答正文}，用来验 id 顺序。

    为什么要拿原文比：库里没存"这个块是该 QA 的第几块"，所以只能反过来验 ——
    把块按 id 顺序排好，看它们在原文里是不是也按顺序出现。
    """
    m = {}
    for rec in kb:
        try:
            conv = rec["conversations"]
            q = conv[0]["value"].strip()
            a = conv[1]["value"].strip()
        except (KeyError, IndexError, TypeError):
            continue
        m.setdefault(q, a)   # 同题干重复出现的，保留第一次
    return m


def rerank_with_id(client, collection_name, query_emb, query_text, reranker,
                   top_k=TOP_K, recall=RECALL):
    """跟 OREantest.rerank_search 同一套逻辑，只多留一个 id。

    为什么这里要抄一遍：线上那份的返回 dict 是 {score,title,text,source}，**没有 id**。
    而"两个块在原文里是否相邻"只能靠 id 顺序 —— 也就是说 C1-a 一旦要做，
    这个 id 就得补进 rerank_search 的返回值。这里先不动生产代码。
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
    ranked = sorted(zip(items, scores), key=lambda t: t[1], reverse=True)[:top_k]
    return [{"score": float(sc), **ent} for (_, ent), sc in ranked]


def query_by_title(client, collection_name, title):
    """按 title 精确捞一个 QA 的全部 chunk。返回 [] 表示查得到但一条没有；
    抛异常表示 client.query 这条路本身走不通（要换方案）。"""
    return client.query(collection_name=collection_name,
                        filter=f'title == "{esc(title)}"',
                        output_fields=["id", "text"], limit=MAX_CHUNK_ROWS)


# ============================================================================
#  检查 ②：source 里到底是什么
# ============================================================================
def check_source(hits_per_q):
    hr("② source 里到底是什么？（预期：文件路径 → 溯源该改标 title）")
    all_hits = [h for _, hits in hits_per_q for h in hits]
    seen = []
    for h in all_hits:
        if h["source"] not in seen:
            seen.append(h["source"])
    print(f"25 题 × top{TOP_K} = {len(all_hits)} 条命中，source 去重后有 {len(seen)} 种：")
    for s in seen[:10]:
        print(f"    {_safe(repr(s))}")
    if len(seen) > 10:
        print(f"    ...（还有 {len(seen) - 10} 种）")
    if all_hits:
        h = all_hits[0]
        print("\n对照 —— 同一条记录里另一个字段 title（=原问题）：")
        print(f"    {_safe(h['title'][:80])}")
        print("\n→ 用户看到哪个才有用，这里一眼就分得清。")


# ============================================================================
#  检查 ③：top-8 里有多少对兄弟块（★ 决定 C1-a 做不做）
# ============================================================================
def check_siblings(hits_per_q):
    hr("③ 现在的 top-8 里，有多少对“兄弟块”？（★ 决定 C1-a 做不做）")
    print(f"{'idx':>7} {'不同QA':>7} {'多出块':>7}  同源明细")
    print("-" * 78)
    q_with_sib = 0
    total_extra = 0
    gap_stat = Counter()
    total_slots = 0

    for idx, hits in hits_per_q:
        total_slots += len(hits)
        c = Counter(h["title"] for h in hits)
        dup = {t: n for t, n in c.items() if n > 1}
        extra = sum(n - 1 for n in dup.values())
        if dup:
            q_with_sib += 1
            total_extra += extra

        ids_by_title = {}
        for h in hits:
            ids_by_title.setdefault(h["title"], []).append(h["id"])

        parts = []
        for t, n in dup.items():
            gid = sorted(ids_by_title[t])
            gaps = [gid[i + 1] - gid[i] for i in range(len(gid) - 1)]
            for g in gaps:
                gap_stat[g] += 1
            parts.append(f"{n}次 ids={gid} 间隔={gaps}")

        mark = "  <<" if dup else ""
        print(f"{idx:>7} {len(c):>7} {extra:>7}  "
              + _safe("; ".join(parts)) + mark)

    n = len(hits_per_q)
    print("-" * 78)
    print(f"结论：{n} 题里有 {q_with_sib} 题的 top-{TOP_K} 含同源多块；"
          f"共 {total_extra} 个块是“多出来的兄弟块”")
    print(f"      占 {total_slots} 个坑的 {total_extra / max(total_slots, 1):.1%}")

    if gap_stat:
        print("\n同源块之间的 id 间隔分布（间隔=1 才敢断定“原文相邻”）：")
        for g, cnt in sorted(gap_stat.items()):
            tag = ("  ← 原文相邻，可直接拼"
                   if g == 1 else
                   "  ← 不确定：中间那个块可能被去重删了，也可能本来就不相邻")
            print(f"    间隔 {g:>6}: {cnt} 对{tag}")
    if q_with_sib == 0:
        print("\n⚠️  一个同源块都没出现 → C1-a 跨块拼接没有料可拼，直接不做，")
        print("    把精力放到 C1-d（按块裁剪）和 C1-c（溯源改 title）上。")


# ============================================================================
#  检查 ④：一个 QA 有几个 chunk（顺便验 client.query 能不能用）
# ============================================================================
def check_qa_size(client, collection_name, titles_to_check):
    hr("④ 同一个 QA 一共有几个 chunk？（顺便验 client.query 能不能跑）")
    print("说明：OREantest 里从没有过 client.query 的先例，这一步同时是在探路。\n")
    sizes = []
    for t in titles_to_check:
        try:
            rows = query_by_title(client, collection_name, t)
        except Exception as e:
            print(f"❌ client.query 走不通：{e!r}")
            print("→ 拿块数就得换方案：调大 recall 看一次能捞出几块（更粗，但能绕开）")
            return
        sizes.append(len(rows))

    if not sizes:
        print("（没有可查的标题，跳过）")
        return

    sizes.sort()
    print(f"查了 {len(sizes)} 道 QA（评测题的 gold），块数分布：")
    print(f"    最少 {sizes[0]}  中位 {sizes[len(sizes) // 2]}  最多 {sizes[-1]}  "
          f"平均 {sum(sizes) / len(sizes):.1f}")
    dist = Counter(sizes)
    print("    直方图：", "  ".join(f"{k}块×{v}题" for k, v in sorted(dist.items())))
    print("\n→ 这就是跨块拼接“最多能拼回来多少”的上限。")


# ============================================================================
#  检查 ①：id 递增等不等于文档顺序（★ 拼接的地基）
# ============================================================================
def check_id_order(client, collection_name, titles_to_check, q2a):
    """把每个 QA 的 chunk 按 id 排好，逐个去原文里找位置，要求位置严格递增。

    这才是"id 顺序 = 文档顺序"的真正证明 —— 光看 id 是递增的没用，
    要证明它递增的方向跟原文从前到后的方向一致。
    """
    hr("① id 递增到底等不等于文档顺序？（★ 拼接的地基）")
    print("验法：把同一 QA 的 chunk 按 id 排好 → 逐个在原始回答正文里找位置 →")
    print("      要求每个块都出现在前一个块的后面。对上 = id 顺序就是原文顺序。\n")

    print(f"{'原问题(截断)':<28} {'块数':>5} {'直接命中':>8} {'去首行命中':>10} {'找不到':>7}  判定")
    print("-" * 78)

    ok_cnt = bad_cnt = skip_cnt = 0
    total_direct = total_stripped = total_missing = 0

    for t in titles_to_check:
        orig = q2a.get(t)
        if not orig:
            skip_cnt += 1
            continue
        try:
            rows = query_by_title(client, collection_name, t)
        except Exception as e:
            print(f"❌ client.query 走不通：{e!r}")
            return
        if not rows:
            skip_cnt += 1
            continue

        rows = sorted(rows, key=lambda r: r["id"])
        pos = 0
        direct = stripped = 0
        missing = []
        for r in rows:
            txt = (r["text"] or "").strip()
            if not txt:
                continue
            p = orig.find(txt, pos)
            if p >= 0:
                direct += 1
                pos = p + len(txt)
                continue
            # 超长块被拆过：非首段会补一行"块首标题行"，那一行在原文里不连续
            parts = txt.split("\n", 1)
            if len(parts) > 1:
                p = orig.find(parts[1], pos)
                if p >= 0:
                    stripped += 1
                    pos = p + len(parts[1])
                    continue
            missing.append(r["id"])

        total_direct += direct
        total_stripped += stripped
        total_missing += len(missing)
        verdict = "✅ 顺序对" if not missing else f"❌ {len(missing)} 块对不上"
        if missing:
            bad_cnt += 1
        else:
            ok_cnt += 1
        label = _safe(t[:24])
        print(f"{label:<28} {len(rows):>5} {direct:>8} {stripped:>10} {len(missing):>7}  {verdict}")
        if missing:
            print(f"{'':28} 对不上的 id：{missing[:8]}{' ...' if len(missing) > 8 else ''}")

    print("-" * 78)
    print(f"汇总：{ok_cnt} 道完全对得上，{bad_cnt} 道有块对不上，{skip_cnt} 道语料里没找到")
    print(f"      块级：直接命中 {total_direct}，去首行后命中 {total_stripped}，找不到 {total_missing}")
    if bad_cnt == 0 and ok_cnt > 0:
        print("\n✅ 结论成立：id 递增 = 文档顺序。拼接可以靠'同 title + id 排序'来定块的先后。")
    elif ok_cnt == 0:
        print("\n⚠️  一道都没验成 —— 先别往下走，检查 query_by_title 捞出来的是不是空。")
    else:
        print("\n⚠️  有对不上的块 —— 别急着做拼接，先看这些块是不是超长拆分的产物，"
              "或者去重跳号导致的；顺序不可靠的话拼接会把不连续的段落焊在一起（等于造谣）。")


# ============================================================================
#  检查 ⑤：现在的 context 有多长（给 C1-d 定预算）
# ============================================================================
def check_context_len(hits_per_q):
    hr("⑤ 现在的 context 有多长？（给 C1-d 的 token 预算定标尺）")
    print("现在线上每块拼成 '\\n【文档来源：src】\\n' + text，这里按同样口径算。\n")
    print(f"{'idx':>7} {'块数':>5} {'字符数':>8} {'最长块':>7} {'中位块':>7}")
    print("-" * 78)
    totals, maxes, medians = [], [], []
    for idx, hits in hits_per_q:
        lens = [len(h["text"]) for h in hits]
        if not lens:
            continue
        total = sum(len(h["source"]) + len(h["text"]) + 12 for h in hits)
        lens_sorted = sorted(lens)
        med = lens_sorted[len(lens_sorted) // 2]
        totals.append(total)
        maxes.append(max(lens))
        medians.append(med)
        print(f"{idx:>7} {len(hits):>5} {total:>8} {max(lens):>7} {med:>7}")

    if not totals:
        return
    totals.sort()
    print("-" * 78)
    n = len(totals)
    print(f"25 题的 context 字符数：最少 {totals[0]}  中位 {totals[n // 2]}  最多 {totals[-1]}")
    print(f"单块最长 {max(maxes)}  块长中位 {sorted(medians)[n // 2]}")
    print(f"\n线上本地那行 rag_context[:3600] 会切掉：")
    over = [t for t in totals if t > 3600]
    print(f"    {len(over)}/{n} 题的 context 超 3600 字符（也就是被硬截）")
    if over:
        print(f"    被切掉的比例最高约 {1 - 3600 / max(over):.0%}（最多的那题 {max(over)} 字符）")
    print("\n→ 云端换成 DeepSeek 后预算放宽，这些数字就是'放宽到多少够用'的依据。")


# ============================================================================
def main():
    print("C1 开工前置探查 —— 五个问题一次跑完（不碰任何生产代码）")

    hr("第零步：加载尺子（评测题 + 语料）+ 模型 + 库")
    rows = load_eval_rows()
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    for row in rows:
        row["gold"] = kb[row["idx"]]["conversations"][0]["value"].strip()
    print(f"评测题 {len(rows)} 条；语料 {len(kb)} 条 QA")

    q2a = build_corpus_map(kb)

    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, load_reranker)
    my_embedding = load_embedding()
    client = init_milvus_lite()
    collection_name = COLLECTION_NAME
    reranker = load_reranker()
    print("✅ bge + Milvus + reranker 就位（不加载 Qwen）")

    hr("第一步：跑 25 题的真实检索路径（rerank，取 top-8）")
    embs = get_batch_embedding([r["question"] for r in rows], my_embedding)
    hits_per_q = []
    for i, row in enumerate(rows):
        hits = rerank_with_id(client, collection_name, embs[i], row["question"], reranker)
        hits_per_q.append((row["idx"], hits))
        print(f"    {row['idx']:>6}  {len(hits)} 条")
    print("✅ 检索完成")

    check_source(hits_per_q)
    check_siblings(hits_per_q)

    # 检查 ① 要按 title 反查库（每次是全库扫一遍，所以只查该查的）：
    #   25 条 gold（必查，它们是"答案能不能拼全"的主体）
    # + top-8 里出现过不止一次的 title（正是③里那些有兄弟块的，必须验顺序）
    titles_for_order = []
    for row in rows:
        if row["gold"] not in titles_for_order:
            titles_for_order.append(row["gold"])
    for _, hits in hits_per_q:
        c = Counter(h["title"] for h in hits)
        for t, n in c.items():
            if n > 1 and t and t not in titles_for_order:
                titles_for_order.append(t)
    print(f"\n（检查①要按 title 反查库，共 {len(titles_for_order)} 个 title —— "
          f"全库扫，太多会很慢，所以只查 gold + 有兄弟块的）")

    check_qa_size(client, collection_name, [r["gold"] for r in rows])
    check_id_order(client, collection_name, titles_for_order, q2a)
    check_context_len(hits_per_q)

    hr("跑完了")
    print("把上面五节的结果贴回来，就能定 C1 的方案了：")
    print("  ③ 决定 C1-a（跨块拼接）做不做")
    print("  ① 决定拼接的先后怎么定（靠 id 还是得想别的办法）")
    print("  ② 决定 C1-c 溯源改成什么")
    print("  ④ 决定拼接的收益上限")
    print("  ⑤ 决定 C1-d 的 token 预算放宽到多少")


if __name__ == "__main__":
    main()
