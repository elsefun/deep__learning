# -*- coding: utf-8 -*-
"""E2 真机验收：起真服务、问一句带自述的话，看 logs/memory.jsonl 有没有真的多一行。

    ../venv/Scripts/python.exe -X utf8 _verify_e2.py

⚠️ 用 Python requests 而不是 curl：zh-CN Windows 的 Git Bash 会把命令行里的中文
   按 GBK 喂给 curl，服务端按 UTF-8 解出来就是乱码（E1-b 验收时踩过）。

验的是三件事（都是二值）：
  ① 记忆真的落盘了（不是只 print 了一行）
  ② 归属 uid 就是这次请求的 cookie（E3 分人靠它）
  ③ source_turn 跟 turns.jsonl 那一轮的 ts 对得上（"追回原始那一轮"那根线头）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import json
import re
import sys
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8000"
HERE = Path(__file__).resolve().parent.parent
MEM = HERE / "logs" / "memory.jsonl"
TURNS = HERE / "logs" / "turns.jsonl"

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


s = requests.Session()
n_mem0, n_turn0 = len(lines(MEM)), len(lines(TURNS))
print(f"起点：memory.jsonl {n_mem0} 行 / turns.jsonl {n_turn0} 行")

q = "我是做海洋遥感方向的，现在在写毕业论文。温跃层是什么？"
r = s.post(BASE + "/chat", data={"question": q, "deep_think": "0"}, timeout=300)
uid = s.cookies.get("rag_uid")
check("/chat 返回 200", r.status_code == 200, r.status_code)
check("拿到了 uid cookie", bool(uid), s.cookies.get_dict())

# 记忆抽取在**后台线程**里跑 —— 得给它一点时间。轮询而不是死等固定秒数：
# 抽完就立刻走，抽得慢也不会误判（最多等 60 秒，超时就是真的没写）。
deadline = time.time() + 60
while time.time() < deadline and len(lines(MEM)) == n_mem0:
    time.sleep(1.0)
wait = round(time.time() - (deadline - 60), 1)

mem = lines(MEM)
check(f"★ 记忆真的落盘了（等了 {wait}s，不是只 print 了一行）", len(mem) > n_mem0,
      f"{n_mem0} -> {len(mem)}")

if len(mem) > n_mem0:
    new = mem[n_mem0:]
    print(f"    新落盘的记忆：{[(m['kind'], m['text']) for m in new]}")
    check("★ 归属 uid 就是这次请求的 cookie（E3 分人靠它）",
          all(m["uid"] == uid for m in new), [m["uid"] for m in new])
    check("★ source_turn 跟 turns.jsonl 那一轮的 ts 对得上（能追回原始那一轮）",
          all(m["source_turn"] == lines(TURNS)[-1]["ts"] for m in new),
          ([m["source_turn"] for m in new], lines(TURNS)[-1]["ts"]))
    check("★ 每条都有 id（能删）和 ts（能看什么时候记的）",
          all(m.get("id") and m.get("ts") for m in new), new)
    check("★ 记的内容确实来自这一轮（不是知识库里的知识）",
          any(any(k in m["text"] for k in ("遥感", "毕业论文", "论文", "毕设")) for m in new),
          [m["text"] for m in new])
    check("抽出来的 kind 在四个枚举里",
          all(m["kind"] in ("fact", "goal", "constraint", "correction") for m in new),
          [m["kind"] for m in new])

print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")
sys.exit(1 if fails else 0)
