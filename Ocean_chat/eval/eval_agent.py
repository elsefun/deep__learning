# -*- coding: utf-8 -*-
"""G3 付费尺子：**循环到底买没买到东西**（单跳 vs 循环，配对逐题数胜负平）。

    ../venv/Scripts/python.exe -X utf8 eval_agent.py            # 全量 17 题（要花钱）
    ../venv/Scripts/python.exe -X utf8 eval_agent.py 5          # 先跑 5 题试水
    ../venv/Scripts/python.exe -X utf8 eval_agent.py selftest   # 纯本地，不花钱、不连库

⚠️ **跑之前先把网页关掉** —— `import main_web` 会连 Milvus-Lite（单进程独占锁）。

【它问的是哪一件事】
    G1 把循环做出来了，但**没量过它值不值**。这一把尺子量的是：
    同一个问题，**循环开着的回答**跟**循环关掉的回答**，哪个更好？
    —— 差距按**逐题配对**数胜负平，不看均值（B-1：均值会骗人）。

【两组只差一个开关】
    single：`web.AGENT_LOOP = False` → `agent_loop` 里 `max_steps = 1`（= G1 之前的行为）
    loop  ：`web.AGENT_LOOP = True`  → 最多 `MAX_STEPS` 步
    ★ 两组都是**同一个 `agent_loop`**、同一份提示词、同一个检索 —— 唯一变量就是步数上限。
      （所以"循环坏了"和"循环没用"在这里分得开：先看结构指标，再看回答质量。）

【四个指标，分两层看】
    结构层（**不花钱、只看日志**，先看这一层）：
      · `hop2_in`  —— 第二步点名要的那篇（gold hop2 chunk）**进没进最终上下文**
      · `term_in`  —— 那个只有第二跳才有的词（如「壁内突」）**有没有出现在回答里**
      · 步数 / 上下文总字数
    回答层（要花钱，DeepSeek 当裁判）：
      · `coverage` —— 对**本题预置的要点**（facts_hop1 + facts_hop2）覆盖了几条
      · `faith`    —— 回答里有多少句能在资料里找到依据

    ★★ **结构层必须先看**：如果两组的 `hop2_in` 一样（第一步就捞到了第二跳那篇），
       那回答层的差值**不可能是循环带来的** —— 这时候讨论"循环有没有用"是无效的。

【为什么要点是预置的、不是抽的】
    `data/multihop_set2.json` 每道题自带 `facts_hop1` / `facts_hop2`。
    直接用它们当要点 → **两组天生同一张卷子**，不存在 eval_generation 里
    "两组各抽一次要点、分母不同"那个坑。

【已知局限（写在前头）】
    ① n=17，胜负平差 2 题就能翻盘 —— 只当方向看，不当定理。
    ② 循环多花 1~2 次路由调用，这里记了 `calls` 列，但**没给钱定价**。
    ③ 对照组（single）不是"今天线上的行为"—— 线上现在是循环开着的。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent.parent
SET_PATH = HERE / "data" / "multihop_set2.json"
KB_PATH = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_DIR = HERE / "data"

fails = []


def _safe(t):
    """中文 Windows 控制台是 GBK —— 模型产出里夹个 emoji 就能把尺子自己搞挂。"""
    return str(t).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


# ============================================================
# 一、跑一组（single / loop）—— 调的是**真** agent_loop
# ============================================================

def _title_hit(chunks, hop_title):
    """gold 那篇有没有进最终上下文。

    ★★ **必须按标题比，不能按 `hop1`/`hop2` 当 chunk id 比** —— 题集里那两个数是
       **源 JSON 的行号**，不是 Milvus 的 id。我第一版就按 id 比，两组都是 0/2，
       看起来像"循环没把第二跳捞回来"，实际上是**尺子查错了字段**
       （跟 B-19「拿工具 A 去验它看不见的东西」同族：错的不是产品，是量它的方式）。
       `eval_multihop.py:204` 一直是 `kb[r["hop1"]]["conversations"][0]["value"]` 取标题，
       本函数跟它对齐。
    """
    ht = (hop_title or "").strip()
    if not ht:
        return 0
    for c in chunks:
        t = (c.get("title") or "").strip()
        if not t:
            continue
        if t == ht:
            return 1
        # 入库时 title 字段 max_length=500，超长会被截断 —— 截断的也算命中。
        # 门槛取 400 是为了**别把"同一道题的前缀"当成命中**（短前缀撞车概率高）。
        if len(t) >= 400 and ht.startswith(t):
            return 1
    return 0


def run_arm(q, loop_on, web, hop_titles):
    """跑一道题的一组。返回 dict（一条 CSV 行）。

    ★ 直接调 `web.agent_loop(...)`，**不走 HTTP 端点**：
      端点还会做记忆召回、画像注入、落盘、渲染 —— 那些跟"循环值不值"无关，
      而且会把 `logs/turns.jsonl` 搅进几十行评测数据。
      `agent_loop` 本身是纯的（收字符串、吐事件），正是为了这一刻能单独跑。
    """
    web.AGENT_LOOP = loop_on          # ★ 模块常量，但在 agent_loop 里每次调用现读，改它立刻生效
    t0 = time.perf_counter()
    events = list(web.agent_loop(q["q"], [], "", stream=False))
    dt = time.perf_counter() - t0

    done = next((e for e in events if e["type"] == "done"), None)
    if done is None:
        raise RuntimeError("agent_loop 没吐 done（这是真 bug，不是评测结果）")

    chunks = done.get("chunks") or []
    steps = done.get("steps") or []
    answer = done.get("answer") or ""

    try:
        context = web.render_context(chunks)
    except Exception:
        # 渲染失败不该让整轮评测挂掉：faith 那一条会因此拿不到依据、分数偏低 ——
        # 所以记成 None（"本次不可用"）而不是编一个空串（空串 = 判 0 分，那是假数据）。
        context = None

    return {
        "id": q["id"],
        "arm": "loop" if loop_on else "single",
        "steps": len(steps),
        "tools": " > ".join(s.get("tool", "") for s in steps),
        "args": " > ".join(str(s.get("args_json", ""))[:90] for s in steps),
        "path": " > ".join((s.get("retrieval_path") or "-") for s in steps),
        "n_chunks": len(chunks),
        "ctx_chars": sum(len(c.get("text") or "") for c in chunks),
        # ★ 结构层：gold hop1/hop2 那两篇进没进最终上下文（按标题比，见 _title_hit）。
        "hop1_in": _title_hit(chunks, hop_titles[0]),
        "hop2_in": _title_hit(chunks, hop_titles[1]),
        "term_in": int(bool(q.get("term")) and q["term"] in answer),
        "calls": len(steps) + 1,      # 路由 len(steps) 次 + 生成 1 次（没开深度思考）
        "answer_chars": len(answer),
        "seconds": round(dt, 1),
        "answer": answer,
        "_context": context,          # 只给裁判用，CSV 里不落（太长）
    }


# ============================================================
# 二、裁判（复用 eval_generation，那边已经自检过陷阱题）
# ============================================================

def judge_row(row, points, eg):
    """给一行打 coverage + faith。要点是**本题预置**的，两组共用。"""
    cov = eg.judge_coverage(points, row["answer"])
    row["coverage"] = cov["coverage"]          # None = 本次不可用（裁判没吐合法 JSON/对不齐）
    row["n_points"] = cov["n_points"]
    row["missed"] = cov["missed"]

    if row["_context"] is None:
        row["faith"] = None
        row["faith_note"] = "上下文渲染失败，本次不可用"
    else:
        f = eg.judge_faith(row["_context"], row["answer"])
        row["faith"] = f.get("faith")
        row["faith_note"] = f.get("note") or ""
    return row


# ============================================================
# 三、汇总：配对逐题数胜负平（★ 均值会骗人）
# ============================================================

def summarize(rows):
    """返回 dict：两组的均值 + 配对胜负平。★ 只统计两组**都有效**的题。"""
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["arm"]] = r

    arms = ("single", "loop")

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    out = {"n_questions": len(by_id)}
    for a in arms:
        rs = [v[a] for v in by_id.values() if a in v]
        out[a] = {
            "n": len(rs),
            "steps": mean([r["steps"] for r in rs]),
            "calls": mean([r["calls"] for r in rs]),
            "ctx_chars": mean([r["ctx_chars"] for r in rs]),
            "hop2_in": mean([r["hop2_in"] for r in rs]),
            "term_in": mean([r["term_in"] for r in rs]),
            "coverage": mean([r["coverage"] for r in rs]),
            "faith": mean([r["faith"] for r in rs]),
            "answer_chars": mean([r["answer_chars"] for r in rs]),
        }

    # ---- 配对：coverage 谁高谁赢 ----
    wins = losses = ties = skipped = 0
    for qid, m in by_id.items():
        a, b = m.get("single"), m.get("loop")
        if not a or not b or a["coverage"] is None or b["coverage"] is None:
            skipped += 1
            continue
        if b["coverage"] > a["coverage"] + 1e-9:
            wins += 1
        elif b["coverage"] < a["coverage"] - 1e-9:
            losses += 1
        else:
            ties += 1
    out["paired"] = {"win": wins, "loss": losses, "tie": ties, "skipped": skipped}

    # ---- 配对：结构层（hop2 进上下文）----
    s_hit = sum(1 for m in by_id.values() if m.get("loop", {}).get("hop2_in") == 1)
    b_hit = sum(1 for m in by_id.values() if m.get("single", {}).get("hop2_in") == 1)
    out["hop2_struct"] = {"single": b_hit, "loop": s_hit, "n": len(by_id)}
    return out


def print_summary(s):
    p = s["paired"]
    print("\n" + "=" * 74)
    print(f"  配对结果（循环 vs 单跳，共 {s['n_questions']} 题，按**覆盖度**逐题比）")
    print(f"    循环胜 {p['win']} / 负 {p['loss']} / 平 {p['tie']}"
          + (f"（另有 {p['skipped']} 题某一组裁判不可用，不计）" if p["skipped"] else ""))
    print("-" * 74)
    hdr = f"    {'':8s} {'步数':>6s} {'调用':>6s} {'上下文':>8s} {'hop2进':>6s} {'词出现':>6s} {'覆盖度':>7s} {'faith':>7s} {'答字数':>7s}"
    print(hdr)
    for a in ("single", "loop"):
        d = s[a]
        def f(v, nd=1, pct=False):
            if v is None:
                return "   —  "
            return f"{v*100:5.1f}%" if pct else f"{v:{nd}.{nd}f}"
        print(f"    {a:8s} {f(d['steps'])} {f(d['calls'])} {f(d['ctx_chars'],0)} "
              f"{f(d['hop2_in'], pct=True)} {f(d['term_in'], pct=True)} "
              f"{f(d['coverage'], pct=True)} {f(d['faith'], pct=True)} {f(d['answer_chars'],0)}")
    print("-" * 74)
    st = s["hop2_struct"]
    print(f"  ★ 结构层：gold hop2 那篇进最终上下文 —— 单跳 {st['single']}/{st['n']}、"
          f"循环 {st['loop']}/{st['n']}")
    if st["loop"] > st["single"]:
        print("  ★ 结构层**有差别** ⇒ 循环确实多捞回了第二跳；那回答层没涨，说明"
              "「资料进来了」没转化成「答得更全」。")
    else:
        print("  ★ 结构层没差别 ⇒ 回答层的差值**不是循环带来的**，先别下结论。")
    print("=" * 74)


# ============================================================
# 四、自检（纯本地，不花钱、不连库）
# ============================================================

def selftest():
    print("=== selftest：汇总逻辑（不调模型、不连库）===")
    rows = [
        # 1: 循环赢（覆盖度 1.0 vs 0.5），hop2 只有循环拿到
        {"id": "A", "arm": "single", "steps": 1, "calls": 2, "ctx_chars": 100,
         "hop2_in": 0, "term_in": 0, "coverage": 0.5, "faith": 1.0, "answer_chars": 50},
        {"id": "A", "arm": "loop", "steps": 2, "calls": 3, "ctx_chars": 80,
         "hop2_in": 1, "term_in": 1, "coverage": 1.0, "faith": 1.0, "answer_chars": 60},
        # 2: 循环输
        {"id": "B", "arm": "single", "steps": 1, "calls": 2, "ctx_chars": 100,
         "hop2_in": 1, "term_in": 1, "coverage": 1.0, "faith": 1.0, "answer_chars": 50},
        {"id": "B", "arm": "loop", "steps": 2, "calls": 3, "ctx_chars": 60,
         "hop2_in": 1, "term_in": 0, "coverage": 0.5, "faith": 1.0, "answer_chars": 40},
        # 3: 平
        {"id": "C", "arm": "single", "steps": 1, "calls": 2, "ctx_chars": 100,
         "hop2_in": 0, "term_in": 0, "coverage": 1.0, "faith": 1.0, "answer_chars": 50},
        {"id": "C", "arm": "loop", "steps": 2, "calls": 3, "ctx_chars": 90,
         "hop2_in": 0, "term_in": 0, "coverage": 1.0, "faith": 1.0, "answer_chars": 55},
        # 4: 一组裁判不可用 → 不进配对
        {"id": "D", "arm": "single", "steps": 1, "calls": 2, "ctx_chars": 100,
         "hop2_in": 0, "term_in": 0, "coverage": None, "faith": None, "answer_chars": 10},
        {"id": "D", "arm": "loop", "steps": 2, "calls": 3, "ctx_chars": 90,
         "hop2_in": 1, "term_in": 1, "coverage": 1.0, "faith": 1.0, "answer_chars": 60},
    ]
    s = summarize(rows)
    p = s["paired"]
    check("配对：胜 1", p["win"] == 1, p)
    check("配对：负 1", p["loss"] == 1, p)
    check("配对：平 1", p["tie"] == 1, p)
    check("配对：裁判不可用的那题被排除", p["skipped"] == 1, p)
    check("★ 均值为 None 的样本被跳过、不参与求均值", s["single"]["coverage"] is not None,
          s["single"]["coverage"])
    check("单跳 hop2 进上下文 = 1/4（只 B 那题）", s["hop2_struct"]["single"] == 1, s["hop2_struct"])
    check("循环 hop2 进上下文 = 3/4（A/B/D）", s["hop2_struct"]["loop"] == 3, s["hop2_struct"])
    check("步数均值：单跳 1.0 / 循环 2.0",
          abs(s["single"]["steps"] - 1.0) < 1e-9 and abs(s["loop"]["steps"] - 2.0) < 1e-9,
          (s["single"]["steps"], s["loop"]["steps"]))
    check("调用次数 = 步数 + 1（路由 N 次 + 生成 1 次）",
          s["loop"]["calls"] == 3.0 and s["single"]["calls"] == 2.0,
          (s["loop"]["calls"], s["single"]["calls"]))

    # 反面对照：**点数一样但内容不同**时，按覆盖率算会判平 —— 这是已知的粗粒度，
    #   记下来免得以后把它当"两组真的等价"。覆盖率不区分"覆盖了哪几条"。
    rows2 = [dict(rows[0]), dict(rows[1])]
    rows2[0]["coverage"] = 0.5
    rows2[1]["coverage"] = 0.5
    s2 = summarize(rows2)
    check("覆盖率相同 → 判平（不区分覆盖的是哪几条，这是已知粗粒度）",
          s2["paired"]["tie"] == 1, s2["paired"])

    # ---- 结构层判据（★ 第一版把 hop 行号当 chunk id 比，两组恒 0）----
    long_title = "问" * 600
    fake_chunks = [{"title": "甲壳动物的卵巢"}, {"title": long_title[:500]}]
    check("命中：标题一致", _title_hit(fake_chunks, "甲壳动物的卵巢") == 1)
    check("命中：入库时被截到 500 字的也算", _title_hit(fake_chunks, long_title) == 1)
    check("不命中：库里没这道题", _title_hit(fake_chunks, "完全无关的题") == 0)
    check("不命中：空的 gold 标题不误判", _title_hit(fake_chunks, "") == 0)
    check("★ 反面对照：id 对得上但标题不对 → 不算命中（hop 是 JSON 行号，不是 chunk id）",
          _title_hit([{"title": "别的题", "ids": [13357]}], "甲壳动物的卵巢") == 0)

    print("\n" + ("全部通过" if not fails else f"{len(fails)} 项没过"))
    return 1 if fails else 0


# ============================================================
# 五、主流程
# ============================================================

def main(argv):
    if len(argv) > 1 and argv[1] == "selftest":
        return selftest()

    limit = None
    if len(argv) > 1:
        try:
            limit = int(argv[1])
        except ValueError:
            print("用法：eval_agent.py [题数|selftest]")
            return 2

    qs = json.loads(SET_PATH.read_text(encoding="utf-8"))
    if limit:
        qs = qs[:limit]

    print("=" * 74)
    print("  G3：循环 vs 单跳（配对逐题）")
    print(f"  题数 {len(qs)}  题集 {SET_PATH.name}  引擎 云端")
    print("  ★ 这一轮会**真花钱**：每题 2 组 × (1~2 次路由 + 1 次生成) + 2 次裁判")
    print(f"  粗估调用数 ≈ {len(qs) * 2 * 3 + len(qs) * 4} 次")
    print("  ⚠️ 跑之前先关网页服务（Milvus-Lite 单进程独占锁）")
    print("=" * 74)

    import main_web as web          # ← 这一行会连 Milvus / 加载 bge / 加载 reranker
    from eval import eval_generation as eg  # ← 裁判：复用那边已经自检过陷阱题的实现

    if not getattr(web, "AGENT_LOOP", False):
        print("\n  ⚠️ 引擎不是 online：AGENT_LOOP 恒为 False，两组会是同一个东西。先停。")
        return 2

    # ★ gold 那两篇的**标题**：`hop1`/`hop2` 是源 JSON 的行号，不是 Milvus id
    #   （见 _title_hit 的注释）。99MB 的 JSON 只读一次，取两个字符串。
    print("\n  读题库取 gold 标题（99MB，几秒）…")
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))

    points_by_id = {}
    rows = []
    t_all = time.perf_counter()

    for k, q in enumerate(qs, 1):
        pts = list(q.get("facts_hop1") or []) + list(q.get("facts_hop2") or [])
        points_by_id[q["id"]] = pts
        hop1_title = kb[q["hop1"]]["conversations"][0]["value"].strip()
        hop2_title = kb[q["hop2"]]["conversations"][0]["value"].strip()
        print(f"\n[{k}/{len(qs)}] {q['id']}  {q['q'][:44]}")
        for arm_name, loop_on in (("single", False), ("loop", True)):
            try:
                row = run_arm(q, loop_on, web, (hop1_title, hop2_title))
            except Exception as e:
                # ★ 一组炸了不等于另一组不能跑 —— 但**必须记下来**，不许静静跳过。
                print(f"    [{arm_name}] 跑挂了：{_safe(repr(e))[:160]}")
                applog_row = {"id": q["id"], "arm": arm_name, "error": repr(e)[:200]}
                rows.append(applog_row)
                continue
            try:
                row = judge_row(row, pts, eg)
            except Exception as e:
                print(f"    [{arm_name}] 裁判挂了：{_safe(repr(e))[:120]}")
                row["coverage"] = None
                row["faith"] = None
                row["faith_note"] = f"裁判异常：{repr(e)[:80]}"
            _cov = "—" if row["coverage"] is None else f"{row['coverage'] * 100:.0f}%"
            print(f"    [{arm_name:6s}] 步数={row['steps']} 上下文={row['ctx_chars']}字 "
                  f"hop2进={'是' if row['hop2_in'] else '否'} 覆盖={_cov} "
                  f"{row['seconds']}s")
            rows.append(row)

    good = [r for r in rows if "error" not in r]
    s = summarize(good)
    print_summary(s)

    # ---- 落盘（不覆盖：带时间戳）----
    tag = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_DIR / f"eval_agent_{tag}.csv"
    cols = ["id", "arm", "steps", "calls", "tools", "args", "path", "n_chunks",
            "ctx_chars", "hop1_in", "hop2_in", "term_in",
            "coverage", "n_points", "missed", "faith", "faith_note",
            "answer_chars", "seconds", "answer"]
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in good:
            w.writerow(r)
    print(f"\n  CSV → {out}")
    print(f"  总耗时 {time.perf_counter() - t_all:.1f}s")

    # ---- 退出码：只有**硬错误**才非零。胜负是结果，不是失败 ----
    hard = [r for r in rows if "error" in r]
    if hard:
        print(f"  ⚠️ {len(hard)} 组跑挂了（见上）—— 这不是「循环没用」，是这次没量到")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
