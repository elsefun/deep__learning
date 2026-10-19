# -*- coding: utf-8 -*-
"""G1（循环本体）真机验收 —— 起真服务、发真请求，量「循环到底跑了几步、是不是真有第二步」。

    ../venv/Scripts/python.exe -X utf8 _verify_loop.py

★ 跟 `_verify_e3.py` / `_verify_f.py` / `_verify_g1.py` 同一副形状：
  真 HTTP + 真服务 + 二值断言 + **反面对照**。

★ 为什么叫 `_verify_loop.py` 而不是 `_verify_g1.py`：**那个名字已经被占了**
  （2026-10-15 那轮 G1 = read_document 精读的验收）。路线图里"G1"这个编号用了两次
  （工具那批一次、循环本体一次），脚本名撞车比编号撞车更麻烦 —— 名字错了会跑到
  另一个脚本上去，而它俩都在烧钱。所以这份用**能自解释的名字**。

【⚠️ 它会动你那一段真会话】往当前会话追加 4 轮问答（每轮真调 DeepSeek，
  每轮还会触发一次后台记忆抽取 = 又一次真调用）。**不碰** /session/new、/session/select。

【它验的是三件事，缺一件都不能算通】
  ① 单跳问题**也**会跑第二步 —— 但第二步是模型自己说"够了"（direct_answer），
     不是无脑再查一次。页面上要看得到**两张**路由卡。
  ② 多跳问题第二步**真的取数**，而且参数跟第一步**不一样**（不然就是重复动作被放过去了）。
  ③ ★ 反面对照：一个换算问题**只有一步**（第 1 步就选了不取数的工具 → 直接透传）。
     这条是"循环不是无脑跑满 MAX_STEPS"的证据 —— 缺了它，①②全部可能是假的绿。

★★ 只验 ① 会被蒙过去：`steps` 有两条也可能是"重复动作检测没生效"（两步一模一样）。
   只验 ② 也会：模型答对了第二跳，也可能是**第一步就把两跳的资料都捞回来了**。
   所以 ① 和 ② 必须一起看，而且 ② 要额外查"两次的 args_json 不同"。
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

GATHER_TOOLS = ("search_knowledge", "read_document")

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


def warn(name, extra=""):
    """★ 「没量到」档（2026-10-16 定的）：这一条**既不是通过也不是失败** ——
    它是"这次没拿到可判定的证据"。假报绿和假报红一样坏：前者让人以为验过了，
    后者让真信号淹没在噪声里。所以它只打印、不进 fails。"""
    print("  [WARN] " + name + ("" if not extra else "   <<< " + _safe(extra)))
    warns.append(name)


def _n_lines():
    return len(TURNS.read_text(encoding="utf-8").splitlines()) if TURNS.exists() else 0


def ask_stream(s, question, n_before, timeout=300):
    """走 **/chat/stream** 问一句。返回（这一轮落盘的 log_turn 记录, ndjson 事件表）。

    ★ 为什么走流式那条路而不是 /chat：**"页面上有几张路由卡"只有这条路看得见** ——
      流式是一步发一张（`t.routeSec = addCard(ev.html)`），整页提交那条路只画一张。
      用 /chat 去数卡片数，会得出"永远只有一张"的假结论。
    ★ 按"新增行"取日志而不是"最后一行"：后台记忆抽取线程也在写这个文件。
    """
    r = s.post(URL + "/chat/stream",
               data={"question": question, "deep_think": "0"},
               timeout=timeout, stream=True)
    # ⚠️ 跟读 DeepSeek 那条流是同一个坑：没有 charset 的 content-type 会被 requests
    #    默认成 ISO-8859-1，中文全乱码。
    r.encoding = "utf-8"
    evs = []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.strip():
            continue
        try:
            evs.append(json.loads(line))
        except Exception:
            pass
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, evs


def _steps_table(steps):
    if not steps:
        return "      （steps 是空的）"
    out = []
    for s in steps:
        out.append(f"      第{s.get('step')}步 {s.get('tool')} "
                   f"{str(s.get('args_json'))[:56]}"
                   f"  [{s.get('kind') or '—'}]"
                   f"  资料={s.get('n_chunks')} 路={s.get('retrieval_path') or '—'}"
                   f" 兜底={s.get('by_fallback')} {s.get('seconds')}s"
                   + (f"  exit={s['exit']}" if s.get("exit") else ""))
    return "\n".join(out)


def main():
    print("=" * 78)
    print("  G1 真机验收：agent 循环本体（/chat/stream 那条路）")
    print("  ★ 会往当前会话追加 4 轮问答，每轮真调 DeepSeek（含后台记忆抽取）")
    print("  ★ 不碰 /session/new 和 /session/select（那两个会动你的画像）")
    print("=" * 78)
    ans = input("  先看清楚上面三行，介意就现在 Ctrl+C。继续请输入 yes：").strip().lower()
    if ans != "yes":
        print("  好，没跑。")
        return 1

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
    print("\n=== 1. 单跳问题：第二步应当是模型自己说「够了」 ===")
    q1 = "温跃层是什么？"
    n0 = _n_lines()
    rec1, ev1 = ask_stream(s, q1, n0)
    if not check("第 1 轮落了日志", bool(rec1), rec1):
        print("\n没落盘，后面没法判 —— 先看服务日志。")
        return 1
    st1 = rec1.get("steps") or []
    print("  它实际跑的路：")
    print(_steps_table(st1))
    print(f"  路由器（第一步）原样吐的：{_safe(rec1.get('router_raw'))[:160]}")

    check(f"★ 单跳问题也跑了**两步**（steps={len(st1)}）", len(st1) == 2, len(st1))
    if st1:
        check("第一步是检索（取数那类工具）",
              st1[0].get("tool") in GATHER_TOOLS, st1[0].get("tool"))
        check("★ 而且第一步真的取到了资料（不然「够了」这句话没有依据）",
              (st1[0].get("n_chunks") or 0) > 0, st1[0].get("n_chunks"))
        check("★ 第一步的检索路留痕了（rerank / rrf_fallback，能看出降级没降级）",
              bool(st1[0].get("retrieval_path")), st1[0].get("retrieval_path"))
    if len(st1) == 2:
        check("★★ 第二步是模型自己说「够了」（选了**不取数**的工具，不是无脑再查一次）",
              st1[1].get("tool") not in GATHER_TOOLS, st1[1].get("tool"))
        check("第二步没取数（n_chunks=0）", (st1[1].get("n_chunks") or 0) == 0,
              st1[1].get("n_chunks"))
    else:
        warn("第二步这一步没跑到，判据 ① 这次没量到")

    # ★ 页面上几张卡：只有流式那条路看得见（一步发一张）。
    _cards = [e for e in ev1 if e.get("type") == "route"]
    check(f"★ 页面上是**两张**路由卡（收到 {len(_cards)} 张 route 事件）",
          len(_cards) == 2, len(_cards))
    check("★ 两张都能渲染成 HTML（不是让前端自己拼）",
          all('class="sec route-block"' in (e.get("html") or "") for e in _cards),
          [len(e.get("html") or "") for e in _cards])
    check("★ 页面**没有** observation 事件漏出来（那是喂路由器的摘要，用户看了会莫名其妙）",
          not any(e.get("type") == "observation" for e in ev1),
          [e.get("type") for e in ev1][:12])
    check("这一轮没有 error 事件",
          not any(e.get("type") == "error" for e in ev1),
          [e.get("message") for e in ev1 if e.get("type") == "error"])
    _done1 = [e for e in ev1 if e.get("type") == "done"]
    check("答案非空（循环跑完真生成了）", bool(_done1 and _done1[-1].get("answer")),
          _done1[-1].get("answer", "")[:80] if _done1 else "没有 done")

    # ============================================================
    print("\n=== 2. 多跳问题：第二步该去取**还没拿到**的那一层 ===")
    q2 = "海洋甲壳动物的卵巢里，除了滤泡细胞和卵母细胞，还有哪些结构参与卵黄形成？"
    n1 = _n_lines()
    rec2, ev2 = ask_stream(s, q2, n1)
    if not check("第 2 轮落了日志", bool(rec2), rec2):
        return 1
    st2 = rec2.get("steps") or []
    print("  它实际跑的路：")
    print(_steps_table(st2))

    check("多跳问题至少也跑了两步", len(st2) >= 2, len(st2))
    _gather2 = [s for s in st2 if s.get("tool") in GATHER_TOOLS]
    if len(_gather2) >= 2:
        check("★★ 第二步**真的取数了**（不是模型说「够了」）", True)
        _a0 = st2[0].get("args_json")
        _a1 = _gather2[1].get("args_json")
        check("★★ 而且两次的参数**不一样**（一样的话是被重复检测漏过去的两步空转）",
              _a0 != _a1, (_a0, _a1))
        check("★★ 第二步也拿到了资料", (_gather2[1].get("n_chunks") or 0) > 0,
              _gather2[1].get("n_chunks"))
    else:
        warn("多跳这题第二步没取数（模型自己说够了）—— 判据 ② 这次没量到；"
             "它**不**证明循环坏了，但也没证明它有用")

    _done2 = [e for e in ev2 if e.get("type") == "done"]
    _ans2 = _done2[-1].get("answer") or "" if _done2 else ""
    if "壁内突" in _ans2:
        check("★★ 第二跳那个事实（壁内突）出现在回答里 —— 循环真把「缺的那一层」补上了", True)
    else:
        warn("回答里没出现「壁内突」—— 可能是没查到，也可能是模型没用上；"
             "这一条要人看一遍才判得了（别当成失败，也别当成通过）")

    # ============================================================
    print("\n=== 3. ★ 反面对照：换算问题**只有一步**（循环不是无脑跑满 MAX_STEPS）===")
    # 为什么这一条非有不可：上面 ①② 全部可能由"循环无脑跑两步"解释。
    # 这一问第 1 步就选 calculate（不取数）→ 循环应当**原样透传**，一步都不多跑。
    q3 = "20 节折算成 km/h 是多少？"
    n2 = _n_lines()
    rec3, ev3 = ask_stream(s, q3, n2)
    if not check("第 3 轮落了日志", bool(rec3), rec3):
        return 1
    st3 = rec3.get("steps") or []
    print("  它实际跑的路：")
    print(_steps_table(st3))
    check("★★ 换算问题只有**一步**（第 1 步不取数 → 原样透传，没有第二次路由）",
          len(st3) == 1, len(st3))
    check(f"★ 页面上只有**一张**路由卡（收到 {len([e for e in ev3 if e.get('type') == 'route'])} 张）",
          len([e for e in ev3 if e.get("type") == "route"]) == 1,
          len([e for e in ev3 if e.get("type") == "route"]))
    check("这一轮也没有 error 事件",
          not any(e.get("type") == "error" for e in ev3),
          [e.get("message") for e in ev3 if e.get("type") == "error"])

    # ============================================================
    print("\n=== 4. ★ G2：检索完接着算（动作工具真的执行了吗）—— warn 档 ===")
    # ★ 为什么是 warn 档：**路由器这次会不会选 calculate 不由我们控制**。
    #   没走到就如实说"没量到"，不假装通过 —— 这条纪律是 ask_user 那轮定的。
    #   链条本身已经由 test_agent_plumbing 第 18 节**确定性**地钉住了（那里路由是喂进去的）。
    q4 = "200 米处温度 12℃，800 米处 4℃，温度梯度大约是多少 ℃/100 米？"
    n3 = _n_lines()
    rec4, ev4 = ask_stream(s, q4, n3)
    if check("第 4 轮落了日志", bool(rec4), rec4):
        st4 = rec4.get("steps") or []
        print("  它实际跑的路：")
        print(_steps_table(st4))
        acts = [x for x in st4 if x.get("kind") == "action"]
        if acts:
            a = acts[0]
            check("★★ 动作步真的执行了（kind=action、n_chunks=0、且没并发第二张空白卡）",
                  a.get("n_chunks") == 0, a)
            print(f"  这一次收手原因 exit={st4[-1].get('exit')}")
            if not check("★ 动作步之后没有报 error",
                         not any(e.get("type") == "error" for e in ev4),
                         [e.get("message") for e in ev4 if e.get("type") == "error"]):
                pass
        else:
            warn("这次路由器没走到 calculate —— 链条没在真机上量到"
                 "（单元尺子第 18 节已经确定性地钉住，这里只是想看真实模型会不会用）")

    # ============================================================
    print("\n" + "=" * 78)
    if fails:
        print(f"有 {len(fails)} 项没过：")
        for f in fails:
            print("  - " + f)
    else:
        print("全部通过")
    if warns:
        print(f"\n另有 {len(warns)} 项**没量到**（既不是通过也不是失败，要人看一眼）：")
        for w in warns:
            print("  - " + w)
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
