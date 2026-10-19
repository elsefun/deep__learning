# -*- coding: utf-8 -*-
"""演示 ask_user —— 把四轮对话真跑一遍，打出来给你看。

    ../venv/Scripts/python.exe -X utf8 _demo_ask.py

★ 跟 `_verify_b1.py` 的区别：那个是**验收**（红绿二值 + 反面对照），
  这个是**演示**（只把真机上发生的事原样打出来）。同一个坑不重踩：
  演示也要开新段（额度按段记账），否则"第一次反问、第二次被拦"根本演不出来。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import socket
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent
TURNS = BASE / "logs" / "turns.jsonl"
URL = "http://127.0.0.1:8000"

_p = print


def print(*a, **kw):
    _p(*[str(x).encode("gbk", errors="replace").decode("gbk") for x in a], **kw)


def _n_turns():
    return len(TURNS.read_text(encoding="utf-8").splitlines()) if TURNS.exists() else 0


def ask(s, q, n_before, timeout=300):
    t0 = time.time()
    r = s.post(URL + "/chat", data={"question": q, "deep_think": "0"}, timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == q), {})
    return rec or {}, r.text, time.time() - t0


def show(q, rec, html, dt, show_answer=260):
    tool = rec.get("tool") or "?"
    print(f"\n  你  > {q}")
    print(f"  工具 > {tool}   （{dt:.1f}s）")
    if tool == "ask_user":
        print("\n  ┌─ 页面上的回答（**没有资料卡**）" + "─" * 30)
    else:
        has = "有资料卡" if "检索到的资料" in html else "无资料卡"
        print(f"\n  ┌─ 页面上的回答（{has}）" + "─" * 30)
    ans = (rec.get("answer") or "").strip()
    print("  │ " + ans[:show_answer].replace("\n", "\n  │ "))
    if len(ans) > show_answer:
        print("  │ …")
    print("  └" + "─" * 56)
    return tool


def main():
    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"服务没起来（{e}）—— 先跑 main_web.py")
        return 1

    s = requests.Session()
    s.get(URL + "/", timeout=60)
    s.post(URL + "/session/new", timeout=300)      # 额度按段记账 → 必须从干净的一段开始

    print("=" * 62)
    print("  演示：ask_user —— 让它自己在『该问回去』的时候问一句")
    print("=" * 62)

    # ---- 前两轮：铺出"历史里有两个候选"（反问唯一的正当理由） --------------
    print("\n" + "━" * 62)
    print("  第一幕：先聊两件**不同**的事 —— 这样『它』才有歧义")
    print("━" * 62)
    for q in ("温跃层是怎么形成的？",
              "黑碳在海洋沉积里怎么反映能源消费模式？"):
        n = _n_turns()
        rec, html, dt = ask(s, q, n)
        show(q, rec, html, dt, show_answer=90)

    # ---- 第三轮：真正缺信息的那一句 --------------------------------------
    print("\n\n" + "━" * 62)
    print("  第二幕：★ 来一句真正缺信息的 —— 看它会不会反问")
    print("━" * 62)
    q3 = "那它的深度呢？"
    n = _n_turns()
    rec3, html3, dt3 = ask(s, q3, n)
    tool3 = show(q3, rec3, html3, dt3)
    msg3 = (rec3.get("args") or {}).get("message") or ""
    print(f"\n  路由器写的那句话：{msg3 or '（没填）'}")
    print(f"  回答 == 那句话 ？{rec3.get('answer', '').strip() == msg3.strip()}"
          f"   （这条路上没有第二层生成，所以必须逐字相等）")
    if tool3 == "ask_user":
        print("  ✅ 反问了 —— 而且没查库（所以没资料卡）")
    else:
        print(f"  ⚠️ 它没反问，选了 {tool3}。原样吐的：{str(rec3.get('router_raw'))[:150]}")

    # ---- 第四轮：额度该拦得住了 ------------------------------------------
    print("\n\n" + "━" * 62)
    print("  第三幕：★ 换个新的歧义说法 —— 额度只剩 0，该被按住了")
    print("━" * 62)
    fired = None
    for q4 in ("那它是怎么测出来的？", "这个结论有争议吗？", "它的数据来源是什么？"):
        n = _n_turns()
        rec4, html4, dt4 = ask(s, q4, n)
        raw = str(rec4.get("router_raw") or "")
        show(q4, rec4, html4, dt4, show_answer=90)
        print(f"  模型原样吐的：{raw[:130]}")
        if "ask_user" in raw and rec4.get("tool") != "ask_user":
            fired = q4
            print("  ✅ 它想反问，被守卫按住了 → 降级成检索")
            break
        if rec4.get("tool") == "ask_user":
            print("  ⚠️ 居然又反问了一次？—— 那说明额度没拦住，是真 bug")
            break
        print("  （它这次自己就没想反问，守卫没机会出手，换一句再试）")

    if fired is None:
        print("\n  ⚠️ 这条线**本次没量到**：连问几句，模型都没想再反问。")
        print("     不代表守卫坏了（守卫的行为在 test_agent_plumbing 的 10e 里有 10 条断言钉着），")
        print("     只是这一趟没撞上。按道理**第一次反问之后**额度就是 0 了。")
    else:
        print("\n  对照上面第二幕 —— 同一类问题：")
        print("    · 有额度 → 反问，**不发**资料卡")
        print("    · 没额度 → 检索，**发**资料卡")
        print("  这两条路的分岔口就是 `_guard_ask` 那一行。")

    print("\n" + "=" * 62)
    print("  想自己在浏览器里看： http://127.0.0.1:8000")
    print("  顺序：温跃层… → 黑碳… → 那它的深度呢？")
    print("  （★ 得先在页面上点『新对话』开一段干净的 —— 额度是按段记的）")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
