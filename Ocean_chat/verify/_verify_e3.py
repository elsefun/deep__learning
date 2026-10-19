# -*- coding: utf-8 -*-
"""E3 真机验收 —— 起真服务、发真请求，量"记忆到底有没有在读、读的是不是你的"。

    ../venv/Scripts/python.exe -X utf8 _verify_e3.py
    （验收期间**不要**另开浏览器用同一个 uid 提问 —— 会跟这里抢 turns.jsonl 的"最后一行"）

★ 跟 `_verify_e1b.py` / `_verify_e2.py` 同一副形状：真 HTTP + 真服务 + 二值断言。
  为什么非得起真服务：这一轮的每一条要点都是**接线**（cookie 有没有被纠正、抽屉里
  渲染的是谁、memory_hits 有没有真的落盘）—— 直接调函数测不出这些，只有真发请求才看得到。

★ 判据里最要紧的一条是【反面对照】：第 4 步问知识（该一条都不召回）、
  第 5 步才问跟记忆有关的事。**只验"该召回时召回了"是不够的** ——
  那样"每轮都硬塞全部记忆"也能全绿。两条一起看，才证明阈值那道闸门真的在起作用。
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
MEMORY = BASE / "logs" / "memory.jsonl"
URL = "http://127.0.0.1:8000"
UID_COOKIE = "rag_uid"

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


def _now():
    """这一轮之后的 turns.jsonl 新行长什么样 —— 先记下当前行数，事后只看新增的。"""
    if not TURNS.exists():
        return 0
    return len(TURNS.read_text(encoding="utf-8").splitlines())


def ask(s, question, n_before, timeout=180):
    """问一句，返回（这一轮落盘的那条 log_turn 记录, HTTP 状态码）。

    ★ 为什么按"新增行"取而不是按"最后一行"取：记忆抽取走后台线程、日志也可能有别的写入，
      行数差是最不容易被别的东西插队搞混的取法。
    """
    r = s.post(URL + "/chat", data={"question": question, "deep_think": "0"},
               timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, r.status_code


def main():
    print("=" * 78)
    print("  E3 真机验收（真服务 http://127.0.0.1:8000）")
    print("=" * 78)

    # ---------------------------------------------------------------- 0. 服务在不在
    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"  [FAIL] 服务没起来（{e}）—— 先跑 main_web.py")
        return 1

    # ================================================================
    print("\n=== 1. 一个全新浏览器：uid 从哪来 ===")
    # 没有任何 cookie 的会话 = 用户第一次打开页面。
    fresh = requests.Session()
    r = fresh.get(URL + "/", timeout=60)
    check("首页 200", r.status_code == 200, r.status_code)
    check("★ 页面抽屉里显示的是 uid owner（不是一串 uuid4）",
          "uid owner" in r.text, [l for l in r.text.splitlines() if "uid " in l][:3])
    check("★ 回信里种下的 cookie 就是 owner",
          fresh.cookies.get(UID_COOKIE) == "owner", fresh.cookies.get(UID_COOKIE))

    print("\n=== 2. 一个带着【旧 uid】cookie 的浏览器：那个旧值必须被纠正 ===")
    # 这正是你 F12 里会看到的东西。钉死之前它是个能用的身份，钉死之后它是**错的**，
    # 留着它 = 服务端和浏览器各记一套身份，以后任何"从 cookie 读身份"的代码都会读到旧值。
    stale = requests.Session()
    stale.cookies.set(UID_COOKIE, "b73c34b556ea4593841ef041d63b1b7c")
    r = stale.get(URL + "/", timeout=60)
    # ⚠️ 不能直接 `stale.cookies.get("rag_uid")`：我自己塞的那个 cookie 没有域名，
    #    服务端种的那个带 127.0.0.1，于是 jar 里有两个同名的 → CookieConflictError。
    #    改看**响应头**：那正是浏览器照做的那封信，也是最贴近真机的东西。
    sc = r.raw.headers.getlist("Set-Cookie") if hasattr(r.raw, "headers") else []
    sent = [h for h in sc if h.startswith(UID_COOKIE + "=")]
    check("★ 旧 cookie 被改写成 owner（不是留着不管）",
          any(h.startswith(UID_COOKIE + "=owner;") or h.startswith(UID_COOKIE + "=owner") for h in sent),
          sent or sc)
    check("页面照样 200（换身份不影响渲染）", r.status_code == 200, r.status_code)

    # ================================================================
    print("\n=== 3. 那 4 段老会话还在（迁移没弄丢东西）===")
    # 标题 = 每段第一句提问。前三条是 10-09 那几段，第四条是 10-08 迁移过来的那一段。
    expect = ["我是做海洋遥感方向的", "你好呀", "一般那些能捕捉的海鲜会比较贵", "你做个简单的自我介绍"]
    for t in expect:
        check(f"抽屉里有「{t}…」", t in r.text, t)

    # ================================================================
    print("\n=== 4. 记忆到底有没有在读：反面对照（这一节是 E3 的成败）===")
    s = requests.Session()
    s.get(URL + "/", timeout=60)          # 先拿 cookie，跟浏览器一样

    n0 = _now()
    rec, code = ask(s, "我这台电脑能跑多大的本地模型？", n0)
    check("提问成功（HTTP 200）", code == 200, code)
    hits = rec.get("memory_hits")
    check("★ 落盘里有 memory_hits 这个字段（E3 新增的观测口）", hits is not None,
          list(rec.keys()))
    texts = [h.get("text", "") for h in (hits or [])]
    check("★ 该召回的时候真的召回了：带出「4GB 显存」那条",
          any("显存" in t for t in texts), texts)
    check("注入的记忆不超过 RECALL_TOP_N=3 条", len(texts or []) <= 3, len(texts or []))

    n1 = _now()
    rec2, code2 = ask(s, "温跃层是什么", n1)
    check("提问成功（HTTP 200）", code2 == 200, code2)
    # ★★ 这条是闸门本身：问一个纯知识问题，阈值必须把记忆全挡在外面。
    #    它红了只有两种可能：阈值太低（乱塞），或者记忆被无条件硬塞（没走 recall）。
    check("★★ 问知识时 memory_hits 必须是 []（这就是阈值那道闸门）",
          rec2.get("memory_hits") == [], rec2.get("memory_hits"))
    check("反面对照成立：同一进程里，上一轮召回、这一轮不召回（不是「永远空」）",
          bool(texts), (texts, rec2.get("memory_hits")))

    # ================================================================
    print("\n=== 5. 新说一句自我披露 → 它自己进记忆库 ===")
    mem_before = len(MEMORY.read_text(encoding="utf-8").splitlines())
    n2 = _now()
    ask(s, "我下周要答辩了，有点紧张", n2)
    # 抽取在**后台线程**里跑（DeepSeek 一次调用），这里等它写完。
    print("     （等后台抽取落盘，最多 40 秒）")
    grown = False
    for _ in range(20):
        time.sleep(2)
        if len(MEMORY.read_text(encoding="utf-8").splitlines()) > mem_before:
            grown = True
            break
    new_lines = [json.loads(x) for x in MEMORY.read_text(encoding="utf-8").splitlines()][mem_before:]
    check("★ 记忆库多了一条（而不是 0 条）", grown, new_lines)
    if grown:
        check("新那条挂在 owner 名下（不是又漂出一个新 uid）",
              all(l.get("uid") == "owner" for l in new_lines), new_lines)
        print(f"     新记忆：{[l.get('text') for l in new_lines]}")
    else:
        # ★ 去重上线（2026-10-14）之后，**这个脚本跑第二遍时这里就是不增长**，
        #   而且那是对的 —— 它恰好证明去重拦住了。所以必须把两种"没增长"分开：
        #   库里已经有这句话 = 被去重挡住（正常）；库里没有 = 抽取真的出问题了。
        #   没有这一段的话，第二次跑验收会红在一个看不出原因的地方。
        _all = [json.loads(x).get("text", "")
                for x in MEMORY.read_text(encoding="utf-8").splitlines() if x.strip()]
        if "用户下周要参加答辩" in _all:
            print("     ★ 没增长，是因为库里**已经有**「用户下周要参加答辩」了 ——")
            print("       这是被去重挡住的（不是没抽出来）。去重 2026-10-14 上线。")
            print("       想重验「新事实会入库」，换一句库里没有的话，"
                  "或者先跑 _dedup_memory.py 看一遍库。")
        else:
            print("     ★ 没增长，而且库里**也没有**这句话 —— 这才是真出问题了：")
            print("       去 logs/app.log 找 [降级] 行（抽取整段失败会留痕）。")

    # 刚写进去的那条，下一轮能不能被召回 —— 这一条**允许成功也允许失败**，
    # 因为它取决于措辞（bge-small 对措辞敏感，0.448 那条就是这么漏的）。
    # 所以它不判对错，只打印事实，免得把"模型措辞"的锅算成"代码坏了"。
    n3 = _now()
    rec3, _ = ask(s, "答辩前我该准备些什么", n3)
    _t3 = [h.get("text", "") for h in (rec3.get("memory_hits") or [])]
    print(f"     （观察，不判对错）追问「答辩前我该准备些什么」召回到：{_t3}")

    # ================================================================
    print("\n=== 6. 局域网访问已经关掉（钉死 uid 的另一半，缺一不可）===")
    try:
        lan_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        lan_ip = None
    if lan_ip and not lan_ip.startswith("127."):
        ok = False
        try:
            socket.create_connection((lan_ip, 8000), timeout=2).close()
            ok = True
        except Exception:
            pass
        check(f"★ 局域网地址 {lan_ip}:8000 连不上（预期行为，不是故障）", not ok, lan_ip)
    else:
        print(f"     （拿不到局域网 IP：{lan_ip}，这条由你拿手机实测）")

    print()
    print("=" * 78)
    if fails:
        print(f"  没过的有 {len(fails)} 条：")
        for f in fails:
            print("    · " + f)
    else:
        print("  全部通过")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
