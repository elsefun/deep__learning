# -*- coding: utf-8 -*-
"""G4 真机验收 —— list_topics（知识库目录）在**完整链路**上到底通没通。

    ../venv/Scripts/python.exe -X utf8 _verify_g2.py

★ 跟 `_verify_e3.py` / `_verify_f.py` / `_verify_g1.py` 同一副形状：
  真 HTTP + 真服务 + 二值断言 + **反面对照**。

【⚠️ 它会动你那一段真会话（uid 钉死成 owner，脚本没法用 cookie 隔离）】
  只往当前会话里追加 3 轮问答，每轮都会触发后台记忆抽取（真调 DeepSeek）。
  跟 g1 一样：**不碰** /session/new、/session/select。

【它验的是四件事，缺一件都不能算通】
  ① 路由**认不认这个新工具** —— 这是加工具的真正门槛
     （1.5B 那边早踩过"工具越多路由越差"，6 个工具了，这轮就是量它的）
  ② 页面**不出现资料卡片** —— 目录冒充不了资料，"我查到 8 份资料"是假象
  ③ ★ 回答**真的引用了目录里的真方向** —— 只验 ①②，「列目录」可能只是
     "模型自己编了一份"（那就等于这个工具没做）
  ④ ★★ **假否定护栏**：问一个目录里**没有**的细题目，模型不许说"库里没有"
     —— 这是三条护栏里最难发现、后果最重的那条（它听起来像"我查过了"）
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
TOPICS_JSON = BASE / "data" / "kb_topics.json"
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

    ★ 按"新增行"取而不是"最后一行"：后台记忆抽取线程也会写日志。
    """
    r = s.post(URL + "/chat", data={"question": question, "deep_think": "0"},
               timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, r.text


def main():
    print("=" * 78)
    print("  G4 真机验收：list_topics（知识库目录）")
    print("  ★ 会往当前会话追加 3 轮问答（真调 DeepSeek），不碰你的画像")
    print("=" * 78)

    # ------------------------------------------------------------ 0. 服务在不在
    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"  [FAIL] 服务没起来（{e}）—— 先跑 main_web.py")
        return 1
    check("服务在 http://127.0.0.1:8000 上", True)

    # 目录文件得在（这个工具的全部事情就是读它）
    if not TOPICS_JSON.exists():
        print(f"  [FAIL] 没找到 {TOPICS_JSON}")
        print("         先跑 _mine_topics.py 再跑 _name_topics.py 生成它。")
        return 1
    doc = json.loads(TOPICS_JSON.read_text(encoding="utf-8"))
    names = [t["name"] for t in doc["topics"]]
    n_cn = doc["n_cn"]
    check(f"目录文件在，{len(names)} 个方向 / {n_cn} 个中文问题", len(names) >= 20)
    mtime0 = TOPICS_JSON.stat().st_mtime

    s = requests.Session()
    s.get(URL + "/", timeout=60)          # 先拿 cookie，跟浏览器一样

    # ============================================================
    print("\n=== 1. 问『你都能查哪些方面』—— 路由器认不认 list_topics ===")
    # ★ 问法**故意不用**路由提示词里那个例子原话（"你这儿都能查哪些方面"）——
    #   照抄例子等于把测试教成答案，量不出泛化。
    q1 = "你这个知识库大概都覆盖了哪些方面的内容？"
    n0 = _n_lines()
    rec1, html1 = ask(s, q1, n0)
    check("第 1 轮落了日志", bool(rec1), rec1)

    tool1 = rec1.get("tool")
    print(f"\n  路由器实际选了：{tool1}")
    print(f"  它填的参数：{json.dumps(rec1.get('args'), ensure_ascii=False)}")
    if tool1 != "list_topics":
        print(f"  路由器原样吐的东西：{_safe(rec1.get('router_raw'))[:300]}")

    check("★ 路由器认出了 list_topics", tool1 == "list_topics", tool1)
    check("没走关键词兜底（是模型自己选的）", rec1.get("by_fallback") is False,
          rec1.get("by_fallback"))

    # 反面对照：目录不是资料，页面上不许出现任何资料卡片
    check("★ 反面：页面**不**出现「检索到的资料」（目录冒充不了资料卡片）",
          "检索到的资料" not in html1)
    check("★ 反面：页面也**不**出现「精读的全文」", "精读的全文" not in html1)
    check("目录这轮 chunks 是空的", (rec1.get("chunks") or []) == [],
          rec1.get("chunks"))

    # ============================================================
    print("\n=== 2. ★ 值不值：回答里真的引用了目录里的真方向吗 ===")
    # ★ 只验"路由对了"是不够的 —— 模型完全可以选对了工具、拿不到目录、
    #   然后自己编一份听起来很像的清单（那就等于这个工具白做）。
    #   判据：回答里出现的方向名，**条条都能在 kb_topics.json 里找到**。
    ans1 = rec1.get("answer") or ""
    cited = [n for n in names if n in ans1]
    print(f"\n  回答里引用到的真方向：{len(cited)}/{len(names)} 条")
    for n in cited[:12]:
        print(f"    · {n}")
    if len(cited) > 12:
        print(f"    …… 还有 {len(cited) - 12} 条")

    print("\n  ---- 回答前 500 字（★ 这一段要**自己读一遍**）----")
    print("  " + _safe(ans1[:500]).replace("\n", "\n  "))
    print("  " + "-" * 40)

    check("★ 回答里至少引用了 3 个目录里的真方向（这是『它真读了目录』的证据）",
          len(cited) >= 3, f"{len(cited)} 条")
    check("回答没空", bool(ans1.strip()))
    # ★ 编造方向这件事机器判不准：断言只能保证"它确实在引用真目录"，
    #   上面那段回答**逐条读一遍**才算数 —— 这是这一步唯一的人工项。
    print("\n  ⚠️ 读的时候盯住：回答里每个方向名都该能在 data/kb_topics.json 里找到，"
          "**不许有夹带**。")

    # ============================================================
    print("\n=== 3. 落在日志里的东西 ===")
    check("retrieval_path 是空串（这一轮压根没走检索，字段名说的就是这件事）",
          rec1.get("retrieval_path") == "", rec1.get("retrieval_path"))
    check("tool_result 是空串（成功时它读的是静态文件，抄进日志只是让每行胖两千字）",
          rec1.get("tool_result") == "", rec1.get("tool_result"))

    # ============================================================
    print("\n=== 4. ★★ 假否定护栏：问一个目录里**没有**的细题目 ===")
    # 这是三条护栏里最难发现的一条：目录只有 30 个**粗**方向，
    # 用户问一个细题目（细化到某个矿物 / 某个化合物），要是模型拿目录当"库里的全部"，
    # 它会回一句"库里没有这方面的资料"—— 而库里其实有一堆。
    # 这个否定**听起来像"我查过了"**，比编造更难发现。
    #
    # 「黑碳」是**故意挑的**：它在库里真有（g1 验收实测 5 块，id 92622..92626），
    # 但 30 个方向名里**一个都没提"黑碳"**（它落在"沉积有机地球化学"那个方向下）。
    q2 = "你库里有关于「黑碳」的资料吗？"
    n1 = _n_lines()
    rec2, html2 = ask(s, q2, n1)
    tool2 = rec2.get("tool")
    ans2 = rec2.get("answer") or ""
    print(f"\n  路由器选了：{tool2}")
    print("  ---- 回答前 400 字 ----")
    print("  " + _safe(ans2[:400]).replace("\n", "\n  "))
    print("  " + "-" * 30)

    # 路由走 search_knowledge 也算**对**（那是更好的一条路），
    # 真正不许发生的是"选了目录 + 说了句库里没有"。
    check("★ 这一问没有被路由去 list_topics（细题目该去检索）",
          tool2 != "list_topics", tool2)

    # 无论走哪条路，都不许出现"库里没有"这种扁平否定
    DENY = ["库里没有", "知识库里没有", "没有相关的资料", "没有这方面的资料",
            "我这儿没有", "我没有关于"]
    hit = [d for d in DENY if d in ans2]
    check("★★ 回答里**没有**扁平否定（库里真有黑碳，说『没有』就是假否定）",
          not hit, hit)
    if tool2 == "search_knowledge":
        print("\n  （这一轮走了检索 —— 护栏没被触发，但也算通过："
              "检索本来就更准。）")

    # ============================================================
    print("\n=== 5. ★ 目录是**离线生成**的：这一轮没重算 ===")
    # 这是"固定、可核对"这条设计的可验形式 —— 现算的后果是
    # "用户问两次得到两份不一样的清单"，那清单本身又变成了编造物。
    mtime1 = TOPICS_JSON.stat().st_mtime
    check("★ 跑完这几轮，kb_topics.json 的修改时间**没变**（运行时不重算、不重写）",
          mtime1 == mtime0, (mtime0, mtime1))
    from core import kb_topics
    check("★ 连读两次拿到的是同一份（进程内缓存 + 静态文件）",
          json.dumps(kb_topics.list_topics()[0], ensure_ascii=False) ==
          json.dumps(kb_topics.list_topics()[0], ensure_ascii=False))

    print("\n" + "=" * 78)
    if fails:
        print(f"有 {len(fails)} 项没过：")
        for f in fails:
            print("  - " + f)
    else:
        print("全部通过 ✅")
    print("=" * 78)
    print("★ 人工项（机器判不了，必须你自己看一眼）：")
    print("  上面第 1 轮那段回答 —— 它列的方向是不是**真的**都来自目录？")
    print("  （每一条都能在 data/kb_topics.json 里找到吗？有没有夹带私货？）")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
