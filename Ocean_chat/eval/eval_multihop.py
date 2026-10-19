# -*- coding: utf-8 -*-
"""D1-c 的尺子：**多跳到底值多少钱**。

【量什么】
    `data/multihop_set.json` 里每道题都标了两组事实：
        facts_hop1 —— 光靠 A 就该讲出来的
        facts_hop2 —— ★ 只有 B 才有的，单跳必然缺
    同一道题、同一个问句，跑三遍，**只换上下文怎么来的**：

        single  hits1 前 8                      ← 单跳基线（线上默认行为）
        more    hits1 前 12                     ← 12 块，多出的 4 块来自**第一跳**
        hop     hits1 前 8 + hits2 新增前 4      ← 12 块，多出的 4 块来自**第二跳** ★

    ★★ `hop` 比 `more` 好多少 = **多跳的净值**。
      这两臂**块数一样、底座一样**，唯一差别是那 4 块从哪来 ——
      于是"上下文变多"这个解释被 `more` 臂吃掉了，剩下的只能归因于"检索跳对了"。

【为什么不是 4+4，也不是 8+8】
    - 8+8：预算翻了倍，涨了也分不清是"捞对了"还是"喂多了"。
    - 4+4（本文件上一版）：把主上下文砍半，实测**伤第一跳**（MH01 从 659 字掉到 120 字）——
      拿一个被削弱的基线去比，比出来的差是假的。
    - 8→12：不动基线，只加 4 块，再用 `more` 臂把"加 4 块本身"的收益量出来当底噪。
    ⚠️ 已知偏离：真 agent 的 context 是**越滚越长**的，这里量的是
       "到 12 块为止、这 4 块该给谁"，不是"agent 最终能涨多少"。后者要等循环写完。

【为什么不用 extract_points】
    eval_generation 要靠裁判从 gold 答案里抽要点（所以它强调"一题只抽一次、两组共用"）——
    要点一旦两组各抽一次，分母不同、考的不是同一张卷子。
    这里的 facts **是我人工读 A、B 答案写死的**，天然只有一份，比抽出来的稳。
    ★ 所以本文件的判分链路全程只有 judge_coverage 一个裁判调用，没有第二处。

用法（★ 先关网页 —— Milvus 单进程锁；★ 每次生成+判分都真花钱）：
    ../venv/Scripts/python.exe -X utf8 eval_multihop.py          # 全量 9 道
    ../venv/Scripts/python.exe -X utf8 eval_multihop.py 3        # 只跑前 3 道，先看数对不对
    ../venv/Scripts/python.exe -X utf8 eval_multihop.py --selftest   # 不连库、不花钱
产物：
    eval_result_multihop.csv
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import csv
import io
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

SET_JSON = HERE / "data" / "multihop_set.json"
SET2_JSON = HERE / "data" / "multihop_set2.json"     # 2026-10-17 重造：21 道
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_CSV = HERE / "eval" / "eval_result_multihop.csv"
OUT2_CSV = HERE / "eval" / "eval_result_multihop_v2.csv"      # ★ 跟 v1 分开写，绝不冲掉旧读数

TOP_K = 8                    # 基线臂块数 = 线上默认
DEEP = TOP_K + 4             # ★ 加料臂块数：只调这一个数，三臂预算约束就变了
EXTRA = DEEP - TOP_K         # 4：hop 臂要从第二跳里取几块新的


def load_set(path=None):
    rows = json.load(io.open(path or SET_JSON, encoding="utf-8"))
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    return rows, kb


def _dedup(hits):
    """按 title 去重，保留先出现的（分数高的在前）。"""
    seen, out = set(), []
    for h in hits:
        if h["title"] in seen:
            continue
        seen.add(h["title"])
        out.append(h)
    return out


def hop2_new(hits1, hits2):
    """第二跳带来的、**第一跳的基线 8 块里没有**的新块（按 hits2 的分数顺序）。

    单独拎出来是为了两件事都能测：① `arm_hits` 要拿它拼 hop 臂；
    ② 报告里要看清"这一题的第二跳到底有没有掏出新东西" ——
    ★ 掏不出新的，hop 臂就等于 more 臂，那一道题上的对比是**无意义**的，不能混进平均。
    """
    seen = {h["title"] for h in hits1[:TOP_K]}
    out = []
    for h in _dedup(hits2):
        if h["title"] in seen:
            continue
        seen.add(h["title"])
        out.append(h)
    return out


def arm_hits(hits1, hits2):
    """★ 三臂唯一的差别就在这 8 行。返回 (single, more, hop)。"""
    single = _dedup(hits1[:TOP_K])
    more = _dedup(hits1[:DEEP])

    base = _dedup(hits1[:TOP_K])
    extra = hop2_new(hits1, hits2)[:EXTRA]
    taken = {h["title"] for h in base} | {h["title"] for h in extra}
    # ★ 第二跳掏不满 4 块就从第一跳的 9~12 名补 —— 两臂块数必须一样，
    #   否则量出来的差里混着"上下文长度不同"，那就不是在同预算下比多跳了。
    pad = [h for h in _dedup(hits1[TOP_K:]) if h["title"] not in taken]
    hop = (base + extra + pad)[:DEEP]
    return single, more, hop


def selftest(set2=False):
    """免费自检：只验组装逻辑，不连库、不花钱。"""
    fails = []

    def check(name, cond, extra=""):
        if not cond:
            fails.append(f"{name} {extra}")
        print(f"  {'✓' if cond else '✗'} {name} {extra}")

    h = lambda t, s=1.0: {"title": t, "score": s}
    A = [h(f"A{i}") for i in range(1, 13)]      # 12 块，够 DEEP
    B = [h(f"B{i}") for i in range(1, 7)]

    s, m, p = arm_hits(A, B)
    check(f"single 恰好 {TOP_K} 块", len(s) == TOP_K, f"实际 {len(s)}")
    check(f"more 恰好 {DEEP} 块", len(m) == DEEP, f"实际 {len(m)}")
    check(f"hop 恰好 {DEEP} 块", len(p) == DEEP, f"实际 {len(p)}")
    check("single 就是 hits1 前 8", [x["title"] for x in s] == [f"A{i}" for i in range(1, 9)])
    check("more 就是 hits1 前 12", [x["title"] for x in m] == [f"A{i}" for i in range(1, 13)])

    # ★ 这是整个设计的心脏：hop 臂 = hits1 前 8 + 第二跳新增的 4 块
    check("★ hop 前半是 hits1 前 8（基线没被动过）",
          [x["title"] for x in p[:8]] == [f"A{i}" for i in range(1, 9)])
    check("★ hop 后半 4 块来自第二跳",
          [x["title"] for x in p[8:]] == ["B1", "B2", "B3", "B4"])

    # ★ 反面对照：第二跳带来的东西**不许**出现在 single / more 里，
    #   否则"这一跳是白跳"和"这一跳有用"在读数上分不开。
    check("★ 第二跳的块进不了 single", "B1" not in [x["title"] for x in s])
    check("★ 第二跳的块进不了 more", "B1" not in [x["title"] for x in m])

    # ★ 第二跳掏不满 4 块时，必须从第一跳 9~12 名补齐（块数守恒）
    s2, m2, p2 = arm_hits(A, [h("B1")])
    check("第二跳只给 1 块 → hop 仍凑满 12 块（从 hits1 补）", len(p2) == DEEP, f"实际 {len(p2)}")
    #   base = A1..A8，extra = B1，补齐取 hits1[8:] 里没被占的前 3 个 = A9/A10/A11
    check("补齐的那 3 块来自 hits1 第 9~12 名，按序",
          [x["title"] for x in p2[9:]] == ["A9", "A10", "A11"],
          f"实际 {[x['title'] for x in p2[8:]]}")

    # ★ 第二跳一块新东西都没掏出来时，hop 必须**退化成 more**（不是退化成错的形状）
    s3, m3, p3 = arm_hits(A, [h("A1"), h("A2")])       # 全是基线里就有的旧块
    check("重叠时去重生效", len({x["title"] for x in p3}) == len(p3))
    check("★ 第二跳全是旧块 → hop 与 more 完全一致（该题对比无意义）",
          [x["title"] for x in p3] == [x["title"] for x in m3],
          f"hop={[x['title'] for x in p3[8:]]}")

    # hop2_new 单独的契约
    check("hop2_new 只返回基线 8 块之外的新块",
          [x["title"] for x in hop2_new(A, [h("A1"), h("Z")])] == ["Z"])
    check("hop2_new 自身去重",
          [x["title"] for x in hop2_new(A, [h("Z"), h("Z")])] == ["Z"])

    rows, _ = load_set(SET2_JSON if set2 else None)
    # ★ 原来这里钉的是 `== 9`。题数不是不变式（重造题集就是来改它的），
    #   真正的不变式是"字段齐 + 不泄漏"——所以改成"能读、非空 + 字段齐"。
    check(f"题集能读、{len(rows)} 道（非空）", len(rows) > 0, f"实际 {len(rows)}")
    need = ("id", "q", "hop1", "term", "hop2", "why", "facts_hop1", "facts_hop2")
    missing = [(r.get("id", "?"), [k for k in need if k not in r]) for r in rows]
    missing = [(i, m) for i, m in missing if m]
    check("每道八个字段齐全", not missing, f"缺字段：{missing}")
    check("每道都有 facts_hop1/hop2 且非空",
          all(r["facts_hop1"] and r["facts_hop2"] for r in rows))
    check("题面里不含 term（泄漏检查）",
          all(r["term"] not in r["q"] for r in rows))
    duppair = {}
    for r in rows:
        duppair.setdefault((r["hop1"], r["hop2"]), []).append(r["id"])
    coll = {k: v for k, v in duppair.items() if len(v) > 1}
    check("没有两道题共用同一对 hop1/hop2", not coll, f"重复：{coll}")

    print(f"\n{'✗ ' + str(fails) if fails else '✓ 全部通过'}")
    return 1 if fails else 0


def main(limit=None, style=None, set2=False):
    from eval import eval_generation as G  # ★ 复用它的 retrieve / generate / judge_coverage

    rows, kb = load_set(SET2_JSON if set2 else None)
    out_csv = OUT2_CSV if set2 else OUT_CSV
    if style:
        rows = [r for r in rows if r.get("style") == style]
        print(f"只跑 style={style} 的 {len(rows)} 道")
    if limit:
        rows = rows[:limit]

    def build_n(hits, n):
        """同 G.build，但块数可调（三臂要喂 8 和 12 两种预算）——
        仍然是生产那个 build_context，本文件不自己拼上下文。"""
        w = G.web()
        return w.build_context(hits, top_n=n, budget=G.cloud.RAG_CONTEXT_BUDGET, join=True)

    csv_rows = []
    for i, r in enumerate(rows, 1):
        q, term = r["q"], r["term"]
        ta = kb[r["hop1"]]["conversations"][0]["value"].strip()
        tb = kb[r["hop2"]]["conversations"][0]["value"].strip()

        # ---- 两次检索：一次问问题，一次问第一跳读出来的 T ----
        hits1, route1 = G.retrieve(q, top_k=DEEP)
        hits2, route2 = G.retrieve(term)
        single, more, hop = arm_hits(hits1, hits2)

        t1 = [h["title"] for h in hits1]
        # ★ A 在不在 top-8：不在了说明这个问句连第一跳入口都够不着，题本身有问题
        a_ok = ta in t1[:TOP_K]
        # ★★ B 会不会**被问句本身**就捞进了基线 8 块 —— 捞进来了，"第二跳"就是白跳的，
        #    这道题量不出多跳。（筛矿时用的是 A 的标题，够不着这个数，只能成题后复验。）
        b_in_single = tb in t1[:TOP_K]
        b_in_deep = tb in t1[:DEEP]
        new2 = hop2_new(hits1, hits2)[:EXTRA]
        got_b = tb in [h["title"] for h in hop]

        print(f"\n[{i}/{len(rows)}] {r['id']} [{r.get('style','?')}]  {q[:36]}")
        print(f"   检索：问句 top1=「{hits1[0]['title'][:24]}」 A进top8? "
              f"{'是' if a_ok else '★否'}   T=「{term}」 top1=「{hits2[0]['title'][:24]}」")
        print(f"   第二跳掏出 {len(new2)} 块新的 → B 进 hop 臂? {'是' if got_b else '否'}"
              f"   ★B 已被问句捞进 8 块? {'★是（这题量不出多跳）' if b_in_single else '否 ✓'}")

        rec = {"id": r["id"], "style": r.get("style", ""),
               "hop1": r["hop1"], "hop2": r["hop2"], "term": term,
               "route1": route1, "route2": route2,
               "a_in_top8": a_ok, "b_in_top8_single": b_in_single,
               "b_in_top12_single": b_in_deep,
               "n_new_from_hop2": len(new2), "b_in_hop": got_b}

        for arm_name, hits, n in (("single", single, TOP_K),
                                  ("more", more, DEEP),
                                  ("hop", hop, DEEP)):
            ctx = build_n(hits, n)
            ans = G.generate(q, ctx)
            c1 = G.judge_coverage(r["facts_hop1"], ans)
            c2 = G.judge_coverage(r["facts_hop2"], ans)
            rec[f"{arm_name}_cov_h1"] = c1["coverage"]
            rec[f"{arm_name}_cov_h2"] = c2["coverage"]
            rec[f"{arm_name}_n1"] = c1["n_covered"]
            rec[f"{arm_name}_n2"] = c2["n_covered"]
            rec[f"{arm_name}_chars"] = len(ans or "")
            rec[f"{arm_name}_miss2"] = c2["missed"]
            # ★ 存答案原文：第一次跑 smoke 时只存了字数，结果"120 字的怪答案"没法看 ——
            #   覆盖度没动到底是"模型没讲"还是"生成就坏了"，没原文就永远查不出来。
            rec[f"{arm_name}_ans"] = (ans or "").replace("\n", " ")[:1200]
            print(f"   {arm_name:<6} hop1 {c1['n_covered']}/{c1['n_points']}"
                  f"   ★hop2 {c2['n_covered']}/{c2['n_points']}  ({rec[f'{arm_name}_chars']}字)")

        csv_rows.append(rec)

    with io.open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # ---- 汇总 ----
    def mean(key):
        v = [r[key] for r in csv_rows if r[key] is not None]
        return sum(v) / len(v) if v else None

    # ★ 只在"第二跳真掏出过新块"的题上算净值 —— 掏不出新的那几道，
    #   hop 臂 == more 臂，它俩的差恒为 0，混进平均只会把净值稀释成假的。
    real = [r for r in csv_rows if r["n_new_from_hop2"] > 0]

    def mean_real(key):
        v = [r[key] for r in real if r[key] is not None]
        return sum(v) / len(v) if v else None

    print("\n" + "=" * 70)
    print(f"  n = {len(csv_rows)} 道（其中第二跳掏出新块的 {len(real)} 道）")
    for arm in ("single", "more", "hop"):
        a, b = mean(f"{arm}_cov_h1"), mean(f"{arm}_cov_h2")
        if a is None or b is None:
            print(f"  {arm:<7} 有 None，看 CSV")
        else:
            print(f"  {arm:<7} 覆盖度  hop1 {a:.0%}   ★hop2 {b:.0%}")
    s2, m2, p2 = mean("single_cov_h2"), mean("more_cov_h2"), mean("hop_cov_h2")
    if None not in (s2, m2, p2):
        print(f"\n  ★★ 多跳的净值：hop2 覆盖度 single {s2:.0%} → more {m2:.0%} → hop {p2:.0%}")
        print(f"     多给 4 块（不管哪来的）  : {(m2 - s2) * 100:+.0f} 个百分点")
        print(f"     这 4 块换成第二跳掏的     : {(p2 - s2) * 100:+.0f} 个百分点")
        print(f"     ★ 多跳本身的增量          : {(p2 - m2) * 100:+.0f} 个百分点")
    if real:
        rs, rm, rp = mean_real("single_cov_h2"), mean_real("more_cov_h2"), mean_real("hop_cov_h2")
        if None not in (rs, rm, rp):
            print(f"\n  只算那 {len(real)} 道（第二跳确实掏出新块的）：")
            print(f"     single {rs:.0%} → more {rm:.0%} → hop {rp:.0%}"
                  f"   ★ 多跳增量 {(rp - rm) * 100:+.0f} 个百分点")
    print(f"  A 进 top-8 的道数：{sum(1 for r in csv_rows if r['a_in_top8'])}/{len(csv_rows)}"
          f"   B 进 hop 臂的：{sum(1 for r in csv_rows if r['b_in_hop'])}/{len(csv_rows)}")
    n_bq = sum(1 for r in csv_rows if r["b_in_top8_single"])
    print(f"  ★ 问句本身就把 B 捞进 8 块的：{n_bq}/{len(csv_rows)}"
          f"   （这些题多跳净值恒 0，不是多跳无效，是题没考到多跳）")
    print("=" * 70)
    print(f"→ {out_csv.name}")


def screen(set2=False, limit=None):
    """★ **只跑检索、不生成、不判分** —— 免费（只花本地 bge 的电）。

    筛矿时用的是 A 的**标题**当第一跳查询；成题后题面是我重写的人话，
    两个不是一回事。所以每条题面都要复验三件事：

        ① A 进得去问句的 top-8 ？  否 → 第一跳入口就断了，题白做
        ② B **不在**问句的 top-8 ？ 否 → 问句自己就捞到了 B，多跳无从谈起
        ③ B 进得去 T 的 top-8 ？   否 → 第二跳断了

    这三条是"这题有没有资格进题集"，跟"多跳值多少钱"是两回事（后者要花钱）。
    """
    from eval import eval_generation as G

    rows, kb = load_set(SET2_JSON if set2 else None)
    if limit:
        rows = rows[:limit]
    bad = {"no_a": [], "b_leaked": [], "no_b2": []}
    print(f"复验 {len(rows)} 道"
          f"（题集 {'multihop_set2.json' if set2 else 'multihop_set.json'}）\n")
    for i, r in enumerate(rows, 1):
        ta = kb[r["hop1"]]["conversations"][0]["value"].strip()
        tb = kb[r["hop2"]]["conversations"][0]["value"].strip()
        h1, _ = G.retrieve(r["q"], top_k=DEEP)
        h2, _ = G.retrieve(r["term"])
        t1 = [h["title"] for h in h1]
        t2 = [h["title"] for h in h2]
        a8 = ta in t1[:TOP_K]
        b8 = tb in t1[:TOP_K]
        b2 = tb in t2[:TOP_K]
        n_new = len(hop2_new(h1, h2))
        if not a8:
            bad["no_a"].append(r["id"])
        if b8:
            bad["b_leaked"].append(r["id"])
        if not b2:
            bad["no_b2"].append(r["id"])
        mark = "✓" if (a8 and not b8 and b2) else "✗"
        print(f"{mark} [{i:>2}] {r['id']:<4} A进8?{'Y' if a8 else 'N'} "
              f"B进问句8?{'★Y' if b8 else 'N'} B进T的8?{'Y' if b2 else 'N'} "
              f"第二跳掏出{n_new}块  | {r['q'][:30]}")

    print("\n" + "=" * 70)
    ok = len(rows) - len({*bad['no_a'], *bad['b_leaked'], *bad['no_b2']})
    print(f"  合格 {ok}/{len(rows)}")
    print(f"  ① 问句够不着 A   : {bad['no_a'] or '无 ✓'}")
    print(f"  ② 问句自己捞到 B : {bad['b_leaked'] or '无 ✓'}   ← 这几道要改题面或淘汰")
    print(f"  ③ 拿 T 够不着 B  : {bad['no_b2'] or '无 ✓'}")
    print("=" * 70)
    return 1 if (bad["no_a"] or bad["b_leaked"] or bad["no_b2"]) else 0


if __name__ == "__main__":
    S2 = "--set2" in sys.argv
    if "--selftest" in sys.argv:
        sys.exit(selftest(S2))
    n, st = None, None
    for a in sys.argv[1:]:
        if a.isdigit():
            n = int(a)
        elif a == "--wide":
            st = "wide"
        elif a == "--narrow":
            st = "narrow"
    if "--screen" in sys.argv:          # ★ 只跑检索，不花钱
        sys.exit(screen(S2, n))
    main(n, st, S2)
