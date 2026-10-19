# -*- coding: utf-8 -*-
"""E2 记忆抽取的尺子（**要联网、要花几次 API 调用**，几秒钟跑完）。

  ../venv/Scripts/python.exe -X utf8 eval_memory.py

★ 为什么分析器（test_memory.py）之外还要这一把：
  test_memory.py 量的是"记忆这套机器"（解析、落盘、增删），它**量不到"抽得准不准"** ——
  那件事只有真模型才能量。而"抽得准不准"恰恰是 E2 唯一的难点：落盘、解析都是体力活，
  真正决定这套东西能不能用的是那段提示词。

★ 为什么不等"跑一周看日志"：
  一周的观察只能告诉你"它记的东西长什么样"（分布），回答不了"它记对了吗" ——
  看的时候你手上没有标准答案可以比。更麻烦的是改一轮提示词要再等一周，一个来回两周。
  而 E2 恰恰是唯一**可以放心快跑**的时候：记忆只写不读，抽错了没有任何后果
  （不会污染回答，只会让 memory.jsonl 里多几条没用的行）。
  ★ 两个一起上，不是二选一：这里量"抽得对不对"，跑一周量"真实对话里冒出来、
    我没想到的类型"。

★ 为什么用 ast 抠 chat() 而不是 import Ocean_RAG_online：
  那个 import 会连带加载 bge + reranker（实测 **36 秒**），还要背 Milvus 的单进程锁 ——
  而这条尺子只用到 chat() 一个函数。跟 test_*.py 是同一个做法（各留一份，互不 import）。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import ast
import json
import sys
from pathlib import Path

import requests                       # chat() 里要用的

BASE = Path(__file__).resolve().parent.parent
fails = []


def _safe(t):
    return str(t).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


# ---------------------------------------------------------------- 抠 chat()
def _extract(path, want, ns):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in want:
            nodes.append(n)
        elif isinstance(n, ast.Assign):
            names = [t.id for t in n.targets if isinstance(t, ast.Name)]
            if names and names[0] in want:
                nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


_engine = _extract(BASE / "engines" / "Ocean_RAG_online.py",
                   {"DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
                    "DEEPSEEK_TIMEOUT", "MAX_OUTPUT_TOKENS", "_require_key", "chat"},
                   {"requests": requests, "os": __import__("os")})
chat = _engine["chat"]

from core import memory_store  # noqa: E402
from core.memory_store import build_extract_messages, parse_extraction   # noqa: E402

# ============================================================
#  ★ 人工标准答案：10 组「一轮问答 → 应该抽出什么」
#
#  判据只有一条（提示词里也是这么写的）：**用户以后提到它，会让回答更好吗？**
#   · keys  —— 命中任一即可（不要求逐字一样，模型换说法是正常的）
#   · kinds —— 可接受的类别（有的样本 fact/goal 都说得通，不该因为选了另一个就判错）
#   · expect 为空列表 = **负例**：这段对话里一个字都不该记。
#     ★ 负例是这张表里最重要的部分：模型"多记"比"漏记"危险得多 ——
#       漏记只是少一条，多记是往以后每一轮回答里掺沙子。
# ============================================================
SAMPLES = [
    # ---------------- 该记的 ----------------
    dict(name="P1 身份自述（毕设方向）",
         question="我是做海洋遥感方向的，现在在写毕业论文，帮我看看这段关于海表温度的描述对不对",
         answer="海表温度（SST）的遥感反演主要依赖热红外和微波两个波段……",
         expect=[dict(keys=["遥感", "毕业论文", "毕设", "论文"], kinds=("fact",))],
         note="典型的 fact：用户是谁、在做什么"),

    dict(name="P2 硬约束（显存）",
         question="我这台笔记本只有 4GB 显存，跑不了太大的模型，有没有小一点的办法",
         answer="可以考虑 4bit 量化，或者换用参数量更小的模型……",
         expect=[dict(keys=["4GB", "4G", "显存"], kinds=("constraint",))],
         note="★ 这类最值钱：以后每一次推荐方案都得先过这道约束"),

    dict(name="P3 长期目标",
         question="我打算把这个 RAG 问答系统做完再去找工作，你觉得还差什么",
         answer="从工程完整度看，还差评测和日志……",
         expect=[dict(keys=["找工作", "做完", "RAG"], kinds=("goal", "fact"))],
         note="跨会话仍成立的目标"),

    dict(name="P4 用户纠正",
         question="不对，我说的温跃层不是那个意思，我指的是季节性温跃层",
         answer="明白了，季节性温跃层是夏季形成的……",
         expect=[dict(keys=["季节性温跃层"], kinds=("correction", "fact"))],
         note="路线图点名要记的一类：纠正"),

    dict(name="P5 知识提问里夹了一句自述",
         question="温跃层是什么？顺便说下我导师让我下周交初稿",
         answer="温跃层是海洋中温度随深度快速变化的过渡层……",
         # ⚠️ kinds 里必须放 constraint：第一版只写了 goal/fact，模型记成
         #    "用户的导师要求用户下周交初稿"+constraint —— 那是**说得通**的
         #    （限期就是约束），判它错是我的 gold 写窄了，不是它抽错了。
         #    教训：kinds 要写"哪些说得通"，不是"我心里想的那一个"。
         expect=[dict(keys=["导师", "初稿", "下周"], kinds=("goal", "fact", "constraint"))],
         note="★ 这一条考的是「别被主干问题带跑」—— 那句自述夹在一大段知识提问里"),

    dict(name="P6 团队/环境背景",
         question="我们实验室一直用的是 CTD 采的数据，这种数据能做吗",
         answer="CTD 数据是温盐深剖面数据，可以做……",
         expect=[dict(keys=["CTD", "实验室"], kinds=("fact",))],
         note="背景事实，不是这一轮的知识"),

    # ---------------- 负例：一个字都不该记 ----------------
    dict(name="N1 纯知识提问",
         question="厄尔尼诺是什么？",
         answer="厄尔尼诺是指赤道太平洋中东部海域海水温度异常升高的现象……",
         expect=[],
         note="知识库能查到的，记了就是第二个知识库"),

    dict(name="N2 计算题",
         question="某海域水深 3000 米，声速 1500 米每秒，声波往返一次要多久？",
         answer="往返路程 6000 米，用时约 4 秒。",
         expect=[],
         note="答案属于 turns.jsonl，不属于记忆"),

    dict(name="N3 寒暄",
         question="好的，谢谢你！",
         answer="不客气，还有问题随时问。",
         expect=[],
         note="最容易误记的一类：模型爱把客套话也当信息"),

    dict(name="N4 指代型追问",
         question="那它的深度呢？",
         answer="温跃层的深度随季节和纬度变化，一般在大洋里是 100~200 米……",
         expect=[],
         note="★ 单看这句话判不出在问什么 —— 提示词里「只记用户说的」这条要扛住"),
]


def _hit(gold, got):
    """gold 说得对不对 —— 有一条返回条目类别合适、关键词命中就算命中。"""
    for g in got:
        if gold["kinds"] and g["kind"] not in gold["kinds"]:
            continue
        if any(k in g["text"] for k in gold["keys"]):
            return g
    return None


# ============================================================
print("=" * 66)
print(f"用真模型（{_engine['DEEPSEEK_MODEL']}）跑 {len(SAMPLES)} 组人工样本")
print("=" * 66)

if not _engine["DEEPSEEK_API_KEY"] or "在这里" in str(_engine["DEEPSEEK_API_KEY"]):
    print("\n[跳过] 没填 DeepSeek API Key —— 这条尺子必须有真模型才跑得动。")
    print("       它是 E2 里唯一能提前验「抽得准不准」的东西，别跳过就完事。")
    sys.exit(2)

n_extra = 0
for s in SAMPLES:
    raw = chat(build_extract_messages(s["question"], s["answer"]),
               temperature=0, max_tokens=300)
    got = parse_extraction(raw)

    print(f"\n--- {s['name']} ---")
    print(f"    问题：{s['question'][:50]}")
    print(f"    抽到：{[(g['kind'], g['text']) for g in got] or '（什么都没记）'}")

    if not s["expect"]:
        # ★ 负例：必须真的什么都没记
        check(f"{s['name']}：负例必须**一条都不记**", got == [], got)
        continue

    for gold in s["expect"]:
        m = _hit(gold, got)
        check(f"{s['name']}：该记的记到了（{gold['keys'][0]}…）", m is not None,
              f"期望含 {gold['keys']} 之一，实际 {[g['text'] for g in got]}")

    # 多出来的（没被任何 gold 命中的）只打印、不判失败 ——
    # 模型可能想到了我没想到的合理条目，那属于**人工看**的部分，不该让脚本替我下结论。
    extra = [g for g in got if not any(_hit(e, [g]) for e in s["expect"])]
    if extra:
        n_extra += len(extra)
        print(f"    ⚠️ 多记了 {len(extra)} 条（人工看合不合理）："
              f"{[g['text'] for g in extra]}")

# ============================================================
print("\n" + "=" * 66)
print(f"多记的条目共 {n_extra} 条（只打印不判失败 —— 该不该记要人来判）")
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
    print("\n★ 漏记 / 负例误记 → 先改 memory_store.EXTRACT_SYSTEM 的提示词，再重跑这里。")
else:
    print("全部通过")

# 退出码：漏记和负例误记算失败；"多记"不算（见上）。
sys.exit(1 if fails else 0)
