# -*- coding: utf-8 -*-
"""B 档真机验收 —— ask_user（反问用户）在**完整链路**上到底通没通。

    ../venv/Scripts/python.exe -X utf8 _verify_b1.py

★ 跟 `_verify_g1.py` / `_verify_g2.py` / `_verify_e3.py` / `_verify_f.py` 同一副形状：
  真 HTTP + 真服务 + 二值断言 + **反面对照**。

【⚠️ 它会不会动你的会话】会 —— 而且**这次必须动**，跟前面几个验收不一样：
  `ask_user` 的额度是**按会话段记账**的（一段最多反问一次）。要在真机上量
  "第一次放行、第二次拦住"，就必须从一个**额度和历史都是已知**的会话段开始。
  所以脚本开工第一件事是 POST /session/new。
    · 你原来那一段**不会丢**，还在左边抽屉里，点一下就回去；
    · 代价是它会触发一次画像抽取（真调 DeepSeek）。
  ★ 要是不开新段，就得去猜"这一段之前反问过没有"—— 猜错的后果是
    **第四轮必然红**，而红的原因跟这个工具对不对毫无关系。

【它验的是四件事，缺一件都不能算通】
  ① 路由**认不认这个新工具** —— 1.5B 那边早踩过"工具越多路由越差"，
     现在是第 7 个，这一问就是量它的
  ② ★ 反问那句话说出来了、而且**不是空话** —— 这一轮不调模型，
     那句话就是路由器原样写的（这跟别的工具形状完全不同）
  ③ ★★ **额度真的拦得住** —— 同一句话问第二遍，路由照样想反问，
     但被守卫压成检索。判据不能只看"最终选了 search_knowledge"：
     那样一个**本来就选检索**的模型也能过（假绿）。得同时看
     `router_raw` 里还有 `ask_user` —— 它想反问，是我们不让。
  ④ ★ 被拦住的那一轮**不发资料卡片**（反问没查库）而第二轮**发**
     —— 这一对才算把两条路都走通了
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
SESSIONS = BASE / "logs" / "sessions.jsonl"
APP_LOG = BASE / "logs" / "app.log"
URL = "http://127.0.0.1:8000"

fails = []
warns = []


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


def warn(name):
    """**没量到** —— 既不是通过、也不是失败，不许假装成任何一边。

    ★ 为什么非要这一档：验收里有一类结局是"这件事今天没发生"，
      硬判成绿是假绿（用户以为验过了），硬判成红是假警报（去修一个没坏的东西）。
      正确做法是**如实说没量到**，让人自己决定要不要重跑。
    """
    print("  [WARN] " + name)
    warns.append(name)


def _n_turns():
    return len(TURNS.read_text(encoding="utf-8").splitlines()) if TURNS.exists() else 0


def _read(path):
    return path.read_text(encoding="utf-8") if path.exists() else ""


def ask(s, question, n_before, timeout=300):
    """问一句，返回（这一轮落盘的 log_turn 记录, 页面 HTML）。

    ★ 按"新增行"取而不是"最后一行"：后台记忆抽取线程也会写日志（同 _verify_g2）。
    """
    r = s.post(URL + "/chat", data={"question": question, "deep_think": "0"},
               timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, r.text


def _current_sid():
    """按 session.py 自己那条规矩算出"当前是哪一段"：**最后一行过谁，谁就是当前**。

    ★ 这里不调 /session 的接口，而是读同一个文件、走同一条规则 ——
      免得验收脚本和产品对"当前段"的理解悄悄分成两份。
    """
    cur = ""
    for ln in _read(SESSIONS).splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if ev.get("sid"):
            cur = ev["sid"]
    return cur


def _ask_events(sid):
    """这一段会话里反问过几次（sessions.jsonl 里 event=ask_user 的行数）。"""
    n = 0
    for ln in _read(SESSIONS).splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if ev.get("event") == "ask_user" and ev.get("sid") == sid:
            n += 1
    return n


def main():
    print("=" * 78)
    print("  B 档真机验收：ask_user（反问用户）")
    print("  ★ 会开一段新会话 + 追加 4 轮问答（真调 DeepSeek）")
    print("    你原来那段不丢，在左边抽屉里点一下就回去")
    print("=" * 78)

    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"  [FAIL] 服务没起来（{e}）—— 先跑 main_web.py")
        return 1
    check("服务在 http://127.0.0.1:8000 上", True)

    s = requests.Session()
    s.get(URL + "/", timeout=60)          # 先拿 cookie，跟浏览器一样

    # ------------------------------------------------------------ 0. 开一段干净的会话
    old_sid = _current_sid()
    s.post(URL + "/session/new", timeout=300)
    sid = _current_sid()
    check("★ 开了一段新会话（额度从此归零 —— 后面『第一次放行』才有意义）",
          bool(sid) and sid != old_sid, (old_sid, sid))
    check("★ 新段的额度确实是空的（读 sessions.jsonl 数出来的，不是猜的）",
          _ask_events(sid) == 0, _ask_events(sid))
    print(f"  老的那一段：{old_sid[:8]}…（还在抽屉里，点得回去）")
    print(f"  这一段：    {sid[:8]}…")

    # ============================================================
    print("\n=== 1. 先把历史铺成『有两个候选』（这是反问唯一的正当理由）===")
    # ★ 反问的判据不是"句子含糊"，是「历史里有几个候选」。所以得先真问出**两个**
    #   不同的话题 —— 拿一段空历史去问"那它的深度呢"，等于在量别的东西。
    n0 = _n_turns()
    _, _ = ask(s, "温跃层是怎么形成的？", n0)
    n1 = _n_turns()
    rec_b, _ = ask(s, "黑碳在海洋沉积里怎么反映能源消费模式？", n1)
    check("两个话题都问过了（第 2 轮的日志在）", bool(rec_b) and rec_b.get("tool"),
          rec_b.get("tool"))
    print(f"  第 2 轮路由器选的是：{rec_b.get('tool')}")
    print("  ⚠️ 这一步**不要求**它选对工具 —— 它只是把『两个候选』摆进历史，"
          "不是这一节要验的东西")

    # ============================================================
    print("\n=== 2. ★ 那句真正缺信息的话：『那它的深度呢？』 ===")
    q3 = "那它的深度呢？"
    n2 = _n_turns()
    rec3, html3 = ask(s, q3, n2)
    check("第 3 轮落了日志", bool(rec3), rec3)

    tool3 = rec3.get("tool")
    ans3 = rec3.get("answer") or ""
    print(f"\n  路由器选了：{tool3}")
    print(f"  它写的那句反问：{rec3.get('args', {}).get('message') or '（没填）'}")
    print("  ---- 页面上用户看到的那句话 ----")
    print("  " + _safe(ans3[:300]).replace("\n", "\n  "))
    print("  " + "-" * 34)
    if tool3 != "ask_user":
        print(f"  路由器原样吐的：{_safe(rec3.get('router_raw'))[:300]}")

    check("★ 路由器认出了 ask_user（第 7 个工具没被挤掉）",
          tool3 == "ask_user", tool3)
    check("没走关键词兜底（是模型自己选的）", rec3.get("by_fallback") is False,
          rec3.get("by_fallback"))

    # ★ 这一轮**不调模型**：那句话就是路由器写的那一句，原样上屏。
    #   所以"回答 == args.message"是这个工具独有的、能一句话钉死的契约。
    _msg = (rec3.get("args") or {}).get("message") or ""
    check("★★ 回答就是路由器写的那句话（这条路上没有第二层生成，所以必须逐字相等）",
          bool(_msg) and ans3.strip() == _msg.strip(), (repr(ans3[:80]), repr(_msg[:80])))
    check("★ 那句话是个**真问题**（带问号），不是一句敷衍",
          "?" in ans3 or "？" in ans3, repr(ans3[:80]))

    # 反面对照：反问不查库 → 页面上不许有资料卡片
    check("★ 反面：页面**不**出现「检索到的资料」（反问这一轮压根没查库）",
          "检索到的资料" not in html3 and "精读的全文" not in html3,
          [k for k in ("检索到的资料", "精读的全文") if k in html3])
    check("反问这轮 chunks 是空的", (rec3.get("chunks") or []) == [],
          rec3.get("chunks"))
    check("retrieval_path 是空串（同『这一轮没走检索』那条规矩）",
          rec3.get("retrieval_path") == "", rec3.get("retrieval_path"))
    check("tool_result 是空串（那句话已经原样进 answer 了，再抄一份只是让日志变胖）",
          rec3.get("tool_result") == "", rec3.get("tool_result"))

    check("★ 额度**真的被扣了一格**（下一问就该被拦了 —— 这是限量的全部意义）",
          _ask_events(sid) == 1, _ask_events(sid))

    # ============================================================
    print("\n=== 3. ★★ 换句话再问：额度该拦得住了 ===")
    # ★ 这一节最要紧的不是"最终走了什么"，而是**它还是想反问、是我们不让**。
    #   只断言 `tool == search_knowledge` 是假绿的温床：一个本来就选检索的模型
    #   也能过。所以必须同时看 router_raw —— 那里应该还留着 ask_user。
    #
    # ★★★ 为什么是**几句话轮流试**，不是把 q3 再问一遍（这是第一版踩的坑）：
    #   把同一句话问第二遍时，模型看历史里**上一轮助手刚追问过**，于是它自己
    #   改去检索了 —— raw 里是 search_knowledge，**守卫根本没被触发**。
    #   第一版把那三条"没触发才有的后果"判成了 FAIL，其实是**尺子假设错了**
    #   （它假设"模型一定会再想反问"，而模型有它自己的主意）。
    #   换成**新的**歧义说法，它才不会觉得"我刚问过"。
    #
    # ⚠️ 但换说法也只是**提高**概率，1.5B / DeepSeek 想怎么选是它的事。
    #    所以下面用的是 `warn`：一句都没触发就如实说"这条线本次没量到"，
    #    既不假装通过，也不报一个跟产品无关的假警报。
    log0 = _read(APP_LOG)
    PROBE_QS = [
        "那它是怎么测出来的？",
        "这个结论有争议吗？",
        "它的数据来源是什么？",
    ]
    fired = None                      # 触发降级的那一轮：(问题, 记录, 页面)
    for _q in PROBE_QS:
        _n = _n_turns()
        _rec, _html = ask(s, _q, _n)
        _raw = str(_rec.get("router_raw") or "")
        print(f"\n  问：{_q}")
        print(f"    路由器最终执行：{_rec.get('tool')}")
        print(f"    模型原样吐的：  {_raw[:160]}")
        if "ask_user" in _raw and _rec.get("tool") != "ask_user":
            fired = (_q, _rec, _html)
            print("    ★ 它想反问，被守卫按住了 —— 就是这一轮")
            break

    if fired is None:
        warn("这一节没量到：连问 %d 句歧义话，模型**都没想再反问**"
             "（回看上面每句的 raw —— 它自己选了检索，守卫就没机会出手）。"
             "★ 这不代表守卫坏了：守卫本身的行为在 test_agent_plumbing.py 的 10e "
             "里有 10 条断言钉着。这里没量到的是『真链路上它被接到位没有』。"
             "★ 想再试一次：等一会儿重跑整个脚本（新开的会话段额度是干净的）。"
             % len(PROBE_QS))
        # 虽然没触发降级，底下那些"降级后该长什么样"的断言依然不许静默跳过 ——
        # 打印出来让读的人知道**哪些没验**。
        print("\n  ---- 以下 5 条本次**未验**（因为没触发降级）----")
        for _x in ("降级成 search_knowledge", "router_raw 里留着 ask_user",
                   "query 是用户原话", "页面出现资料卡片", "app.log 留痕且是 INFO"):
            print(f"    · {_x}")
    else:
        _q, rec4, html4 = fired
        tool4 = rec4.get("tool")
        check("★★ 想反问的那一轮被降级成了 search_knowledge（额度拦住了）",
              tool4 == "search_knowledge", tool4)
        check("★★ 但模型**本来是想反问的**（router_raw 里还是 ask_user）—— "
              "这条是防假绿的关键：少了它，一个本来就选检索的模型也能让上面那条变绿",
              "ask_user" in str(rec4.get("router_raw") or ""),
              str(rec4.get("router_raw"))[:200])
        check("★ 降级的查询词是**用户原话**（不是那句反问 —— 拿问句搜问句查不出东西）",
              (rec4.get("args") or {}).get("query") == _q,
              (rec4.get("args") or {}).get("query"))
        # 反面：这一轮**确实走了检索**，该出现资料卡片（跟第 2 轮配成一对）
        check("★ 反面：降级后页面**出现**了「检索到的资料」（两条路真的不一样）",
              "检索到的资料" in html4, html4[:200])
        check("降级后 chunks 非空（真检索了）", bool(rec4.get("chunks")),
              rec4.get("chunks"))

        # -------------------------------------------------------- 留痕
        new_log = _read(APP_LOG)[len(log0):]
        check("★★ 降级在 app.log 里留了痕（不留痕的话，这件正常发生的事就没法从日志上量）",
              "ask_user" in new_log and "额度" in new_log,
              _safe(new_log[-300:]))
        check("★ 而且它是 INFO（不是 degraded）—— 这是**设计好的天花板**，不是故障。"
              "报成降级，log_degraded 就不值钱了",
              "DEGRADED" not in new_log.upper() and "WARNING" not in new_log.upper(),
              _safe(new_log[-300:]))

    check("★ 额度只被扣了那一次（后面几问被拦下时**不**记账）",
          _ask_events(sid) == 1, _ask_events(sid))

    # ============================================================
    print("\n=== 4. ★ 反问会不会被当成消息存进历史 ===")
    # ★ 反问那一轮的话，紧接着会被 append_turn 存成一条真的 assistant 消息。
    #   如果 take_ask 那次也顺手往 msgs 里塞一份，下一轮的上下文里同一句话
    #   会出现两次 —— 模型会以为自己问了两遍。
    n_assist = 0
    for ln in _read(SESSIONS).splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if ev.get("sid") == sid and ev.get("role") == "assistant" \
                and _msg.strip() and _msg.strip() in str(ev.get("content", "")):
            n_assist += 1
    check("★★ 那句反问在会话历史里**只出现一次**（出现两次 = 模型会以为自己问了两遍）",
          n_assist == 1, n_assist)

    print("\n" + "=" * 78)
    if fails:
        print(f"有 {len(fails)} 项没过：")
        for f in fails:
            print("  - " + f)
    elif warns:
        print("能验的都过了 ✅  —— 但有一块**没量到**，见下面的 WARN")
    else:
        print("全部通过 ✅")
    if warns:
        print(f"\n  ⚠️ 未覆盖 {len(warns)} 块（这不算通过，也不算失败）：")
        for w in warns:
            print("    - " + w)
    print("=" * 78)
    print("★ 人工项（机器判不了，必须你自己看一眼）：")
    print("  上面第 2 节那句反问 —— 它**问得对不对**？")
    print("  （该问的是『你说的是温跃层还是黑碳』这种真歧义；")
    print("    如果它问的是一句空话，比如『你能说清楚点吗』，那这个工具就白加了。）")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
