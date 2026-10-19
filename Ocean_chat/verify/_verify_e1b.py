# -*- coding: utf-8 -*-
"""E1-b 真机验收：起真服务、发真请求，看 logs/sessions.jsonl 里的痕迹。

    ../venv/Scripts/python.exe -X utf8 _verify_e1b.py

⚠️ 用 Python 发请求而不是 curl：zh-CN Windows 的 Git Bash 会把命令行里的中文
   按 GBK 喂给 curl，curl 再把 GBK 字节百分号编码 —— 服务端按 UTF-8 解出来就是
   乱码（第一次验收就是这么翻车的，模型回了一句"这是乱码"）。
   这里的 .encode("utf-8") 是显式的，不受控制台代码页影响。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import json
import re
import sys
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8000"
LOG = Path(__file__).resolve().parent.parent / "logs" / "sessions.jsonl"
TURNS = Path(__file__).resolve().parent.parent / "logs" / "turns.jsonl"

fails = []


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + str(extra)[:300]))
    if not cond:
        fails.append(name)
    return cond


def lines(p):
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def ask(sess, q, deep_think="0"):
    """发一轮整页提交（/chat）。返回 (状态码, 页面里的回答文本)。"""
    r = sess.post(BASE + "/chat", data={"question": q, "deep_think": deep_think},
                  timeout=300)
    m = re.search(r'liveAnswerText">(.*?)</p>', r.text, re.S)
    ans = re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else ""
    return r.status_code, ans


def last_turn_record():
    recs = lines(TURNS)
    return recs[-1] if recs else {}


def msgs(uid):
    """这个 uid 的**消息**行（排除 new_session 标记行）。

    ⚠️ 第一次忘了排 —— 标记行没有 source_turn，断言里就混进一个 None，
       报出来的是"source_turn 对不上"，看着像代码的锅，其实是尺子没滤干净。
    """
    return [e for e in lines(LOG) if e.get("uid") == uid and not e.get("event")]


def session_markers(uid):
    return [e for e in lines(LOG) if e.get("uid") == uid and e.get("event") == "new_session"]


print("=" * 60)
n0 = len(lines(LOG))
print(f"起点：sessions.jsonl 已有 {n0} 行")

# ------------------------------------------------------------------ 第 1 步：新浏览器
s = requests.Session()
code, ans1 = ask(s, "温跃层是什么")
uid = s.cookies.get("rag_uid")
check("第一次请求就种下了 uid cookie", bool(uid), s.cookies.get_dict())
check("第 1 轮返回 200", code == 200, code)
check("第 1 轮答的不是乱码（中文问、中文答）",
      "乱码" not in ans1 and "编码" not in ans1, ans1[:120])
print(f"    第 1 轮回答（前 80 字）：{ans1[:80]}")

m1 = msgs(uid)
check("★ 第 1 轮落进了 sessions.jsonl（user + assistant 两条）",
      [e.get("role") for e in m1] == ["user", "assistant"], [e.get("role") for e in m1])
sid1 = m1[0]["sid"] if m1 else ""
check("★ 两条用的是同一个 sid（同一段会话）", all(e["sid"] == sid1 for e in m1), [e["sid"] for e in m1])
check("★ 每条都带 source_turn，而且跟 turns.jsonl 那行对得上",
      bool(m1) and all(e.get("source_turn") == last_turn_record().get("ts") for e in m1),
      ([e.get("source_turn") for e in m1], last_turn_record().get("ts")))

# ------------------------------------------------------------------ 第 2 步：追问
n_before = len(lines(LOG))
code, ans2 = ask(s, "那它的深度呢")
check("第 2 轮返回 200", code == 200, code)
rec2 = last_turn_record()
check("★ 第 2 轮真的看见了第 1 轮（history_turns=1，不是 0）",
      rec2.get("history_turns") == 1, rec2.get("history_turns"))
check("★ 第 2 轮又问了一次，日志里又多了两条（同一段会话）",
      len(lines(LOG)) == n_before + 2, len(lines(LOG)))
print(f"    第 2 轮回答（前 120 字）：{ans2[:120]}")

# ------------------------------------------------------------------ 第 3 步：新对话
r = s.post(BASE + "/session/new", allow_redirects=False, timeout=30)
check("「新对话」是 303 重定向（浏览器会改用 GET，不会重发 POST）",
      r.status_code == 303, r.status_code)
check("「新对话」指向首页", r.headers.get("location") == "/", r.headers.get("location"))

mark = session_markers(uid)
# 两条标记是**对的**：第一条来自 append 的隐式建会话（第一次说话才建），
# 第二条才是「新对话」。第一次我断言"只有一条"，那是把正常行为判成了 bug。
check("会话文件里留了新会话的标记行（隐式建会话一条 + 「新对话」一条）",
      len(mark) == 2 and mark[-1]["sid"] != sid1, [(m["sid"][:8]) for m in mark])
check("★ 老会话的消息还在文件里（留档，没被删）",
      any(e.get("sid") == sid1 and e.get("role") == "user" for e in lines(LOG)))

code, ans3 = ask(s, "厄尔尼诺是什么")
rec3 = last_turn_record()
check("★ 新对话之后的第一问，历史是空的（上一段没漏进来）",
      rec3.get("history_turns") == 0, rec3.get("history_turns"))
sid3 = msgs(uid)[-1]["sid"]
check("★ 新会话用了新的 sid", sid3 != sid1, (sid1, sid3))

# ------------------------------------------------------- 第 4 步：刷新重发（去重守卫）
n_before = len(lines(LOG))
code, _ = ask(s, "厄尔尼诺是什么")          # 原样再发一遍 = 结果页按刷新
check("重发也是 200（照常回答）", code == 200, code)
check("★ 重发没有让日志增加（去重守卫拦住了）",
      len(lines(LOG)) == n_before, f"{n_before} -> {len(lines(LOG))}")

# 反面对照：换个问题再问，必须照记（守卫只管紧邻的同一句，不能把正常提问也吞了）
n_before = len(lines(LOG))
code, _ = ask(s, "厄尔尼诺对气候有什么影响")
check("反面对照：换一句话问，照常记两条（守卫没吞掉正常提问）",
      len(lines(LOG)) == n_before + 2, f"{n_before} -> {len(lines(LOG))}")

print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")
sys.exit(1 if fails else 0)
