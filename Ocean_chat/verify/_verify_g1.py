# -*- coding: utf-8 -*-
"""G1 真机验收 —— read_document（精读）在**完整链路**上到底通没通。

    ../venv/Scripts/python.exe -X utf8 _verify_g1.py

★ 跟 `_verify_e3.py` / `_verify_f.py` 同一副形状：真 HTTP + 真服务 + 二值断言 + **反面对照**。

【⚠️ 它会动你那一段真会话（uid 钉死成 owner，脚本没法用 cookie 隔离）】
  只做一件事：往当前会话里**追加两轮问答**，两轮都会触发后台记忆抽取（真调 DeepSeek）。
  ★ 它**不碰** `/session/new` / `/session/select` —— 那两个会触发画像抽取、动你真实画像。

【它验的是三件事，缺一件都不能算通】
  ① 路由**认不认这个新工具** —— 这是加工具的真正门槛（1.5B 那边早踩过"工具越多路由越差"）
  ② 取数链路通不通（BM25 对标题 → 按 title 捞全篇 → 拼段）
  ③ ★ 精读**真的比检索多给了东西吗** —— 同一篇，检索给几块 vs 精读给几块。
     这个数是这次改动唯一的"值不值"证据。只验 ①②，「精读」可能只是"又检索了一遍"。

★★ 已知的真实风险（这个脚本就是来量它的）：
   路由器**看不到上一轮的资料卡片** —— 历史里只有问答文本，没有标题清单。
   所以用户说"把刚才那篇展开讲讲"时，路由器只能**自己编一个近似标题**。
   它能编多像？编歪了 BM25 那跳还救得回来吗？这正是 probe_read_doc.py 验过、
   但**只有在真链路上才看得见**的那一环。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import socket
import sys
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent
TURNS = BASE / "logs" / "turns.jsonl"
URL = "http://127.0.0.1:8000"

fails = []


def _safe(t):
    return str(t).encode("gbk", errors="replace").decode("gbk")


_print = print


def print(*a, **kw):
    _print(*[_safe(x) for x in a], **kw)


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


def _n_lines():
    return len(TURNS.read_text(encoding="utf-8").splitlines()) if TURNS.exists() else 0


def ask(s, question, n_before, timeout=300):
    """问一句，返回（这一轮落盘的 log_turn 记录, 页面 HTML）。

    ★ 按"新增行"取而不是"最后一行"：后台记忆抽取线程也会写日志，行数差最不容易被插队搞混。
    """
    r = s.post(URL + "/chat", data={"question": question, "deep_think": "0"},
               timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, r.text


def main():
    print("=" * 78)
    print("  G1 真机验收：read_document（精读）")
    print("  ★ 会往当前会话追加 2 轮问答（真调 DeepSeek），不碰你的画像")
    print("=" * 78)

    # ------------------------------------------------------------ 0. 服务在不在
    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"  [FAIL] 服务没起来（{e}）—— 先跑 main_web.py")
        return 1
    check("服务在 http://127.0.0.1:8000 上", True)

    s = requests.Session()
    s.get(URL + "/", timeout=60)          # 先拿 cookie，跟浏览器一样

    # ============================================================
    print("\n=== 1. 先做一次**普通检索**（这是精读的对照）===")
    q1 = "珊瑚白化是怎么发生的？"
    n0 = _n_lines()
    rec1, html1 = ask(s, q1, n0)
    check("第 1 轮落了日志", bool(rec1), rec1)
    check("第 1 轮走的是检索", rec1.get("tool") == "search_knowledge",
          rec1.get("tool"))
    c1 = rec1.get("chunks") or []
    check(f"第 1 轮拿回了资料（{len(c1)} 份）", bool(c1))

    # 反面对照的一半：**检索那一路不该出现精读的卡片**
    check("★ 反面：检索那一路页面是「检索到的资料」",
          "检索到的资料" in html1)
    check("★ 反面：检索那一路**不**出现「精读的全文」",
          "精读的全文" not in html1)

    if not c1:
        print("\n没检索到资料，后面没法比 —— 先看看检索为什么空。")
        return 1

    # ★★ 挑哪一篇来精读，这件事本身有讲究（第一版就挑错了）。
    #   挑第 1 名 = 挑**最不可能残缺**的那个（排最前、分数最高，块多半早就凑齐了），
    #   于是量出来"精读多给了 0 块" —— 那不是精读没用，是**样本挑偏了**。
    #   要量"补全"这件事，得挑检索给得**最少**的那一份。
    print("\n  检索这 8 份各自的块数：")
    for i, c in enumerate(c1):
        print(f"    {i + 1}. {c['n_merged']} 块  {c['title'][:44]!r}")
    gold = min(c1, key=lambda c: c["n_merged"])
    print(f"\n  → 挑块数最少的来精读：{gold['title'][:46]!r}（检索只给了 {gold['n_merged']} 块）")
    print(f"     ids={gold['ids']}")

    # ============================================================
    print("\n=== 2. 让它**精读**刚才那一篇（路由器得自己认出这是个精读请求）===")
    # ★ 问法故意用大白话：不提工具名、不提"标题"两个字。
    #   标题让它自己从上一轮里认 —— 这才是真实用户会说的话。
    q2 = f"刚才那篇《{gold['title'][:20]}》，把完整内容给我，要全篇"
    n1 = _n_lines()
    rec2, html2 = ask(s, q2, n1)
    check("第 2 轮落了日志", bool(rec2), rec2)

    tool2 = rec2.get("tool")
    print(f"\n  路由器实际选了：{tool2}")
    print(f"  它填的参数：{json.dumps(rec2.get('args'), ensure_ascii=False)}")
    if tool2 != "read_document":
        print(f"  路由器原样吐的东西：{_safe(rec2.get('router_raw'))[:300]}")

    check("★ 路由器认出了精读这个工具", tool2 == "read_document", tool2)
    check("精读没走关键词兜底（是模型自己选的）", rec2.get("by_fallback") is False,
          rec2.get("by_fallback"))

    # 反面对照的另一半
    check("★ 反面：精读那一路页面是「精读的全文」（不再冒充检索）",
          "精读的全文" in html2)
    check("★ 反面：精读那一路**不**出现「检索到的资料」",
          "检索到的资料" not in html2)
    check("★ 精读卡片的分数位不冒充「相关度」（BM25 分跟精排分不可比）",
          "相关度" not in html2)

    c2 = rec2.get("chunks") or []
    check(f"精读那一路拿回了 1 份（实际 {len(c2)}）", len(c2) == 1, c2)
    check("精读给出了非空回答", bool(rec2.get("answer")),
          _safe(str(rec2.get("answer"))[:200]))

    # ============================================================
    print("\n=== 3. ★ 值不值：同一篇，检索给几块 vs 精读给几块 ===")
    if not c2:
        print("  精读没拿回东西，这一段没法比。")
    else:
        d = c2[0]
        same = d["title"] == gold["title"]
        print(f"\n  标题一致：{'是' if same else '否（精读读到了**另一篇**）'}")
        if not same:
            print(f"    检索那篇：{gold['title'][:50]!r}")
            print(f"    精读那篇：{d['title'][:50]!r}")
        print(f"\n  检索路：{gold['n_merged']} 块  ids={gold['ids']}")
        print(f"  精读路：{d['n_merged']} 块  ids={d['ids']}")
        print(f"\n  ★ 精读多给了 {d['n_merged'] - gold['n_merged']} 块 "
              f"（全库这一篇一共 {d['n_merged']} 块）")

        check("★ 精读读的是**同一篇**（BM25 那跳没跑偏）", same,
              (gold["title"][:40], d["title"][:40]))
        check("★★ 精读 != 检索的碎片：它给的是**全篇**（块数不少于检索）",
              d["n_merged"] >= gold["n_merged"],
              (gold["n_merged"], d["n_merged"]))
        check("★ args 里那个标题跟资料卡片上的标题是对得上的（BM25 救回来了）",
              same)

    # ============================================================
    print("\n=== 3b. ★ 精读**独有**的那点价值：按名字取，不受相关度排序摆布 ===")
    # ★ 上面那个对比是"能不能补全"，而检索这条路**通常本来就拼全了** ——
    #   所以补全不是精读的主要价值。主要价值是这一条：
    #   「我要的就是**那一篇**」——检索是按"跟当前问题有多像"排的，
    #   你要的那篇要是跟当前问题不像，它永远进不了 top-8。
    #   精读走的是 title 精确取数，跟问题像不像**一点关系都没有**。
    #
    #   下面这篇是**故意挑的**：它讲黑碳沉积，跟第 1 轮那个"珊瑚白化"毫无关系，
    #   检索路绝不会把它排进来。它的 id/块数是 _chk_gap.py 实测过的（92622..92626 共 5 块）。
    BC_TITLE = "海洋环境中黑碳（BC）的沉积如何反映人类能源消费模式的历史变化？"
    BC_N = 5
    # 问法**故意截短**标题（模拟用户凭印象复述 / 卡片上抄一半）——
    # 顺带再验一次"BM25 那跳能不能救回被截短的标题"。
    q3 = "另外，帮我读一下《海洋环境中黑碳（BC）的沉积如何反映人类能源消费模式》这篇的完整内容"
    n2 = _n_lines()
    rec3, html3 = ask(s, q3, n2)
    c3 = rec3.get("chunks") or []
    print(f"\n  路由器选了：{rec3.get('tool')}")
    print(f"  参数：{json.dumps(rec3.get('args'), ensure_ascii=False)}")
    check("★ 路由器又认出了精读", rec3.get("tool") == "read_document", rec3.get("tool"))
    check(f"精读取回了 1 份（实际 {len(c3)}）", len(c3) == 1, c3)
    if c3:
        d3 = c3[0]
        check("★ 即使标题被截短，BM25 也对回了**同一篇**（不是别的黑碳题）",
              d3["title"] == BC_TITLE, (BC_TITLE[:40], d3["title"][:40]))
        check(f"★ 拿回的是**全篇**（该篇全库共 {BC_N} 块）",
              d3["n_merged"] == BC_N, (BC_N, d3["n_merged"]))
        print(f"\n  ★ 这一篇跟第 1 轮那个「珊瑚白化」的问题毫无关系 ——")
        print(f"    检索路（按相关度排序）永远给不了它，精读按名字取就拿到了 {d3['n_merged']} 块。")

    # ============================================================
    print("\n=== 4. 落在日志里的东西 ===")
    check("retrieval_path 是空串（精读这轮压根没走检索）",
          rec2.get("retrieval_path") == "", rec2.get("retrieval_path"))
    check("tool_result 是空串（整篇在 chunks 里，失败原因才会占这个字段）",
          rec2.get("tool_result") == "", rec2.get("tool_result"))

    print("\n" + "=" * 78)
    if fails:
        print(f"有 {len(fails)} 项没过：")
        for f in fails:
            print("  - " + f)
    else:
        print("全部通过 ✅")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
