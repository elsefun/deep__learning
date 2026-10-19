# -*- coding: utf-8 -*-
"""路由探针 —— 只量一件事：**7 个工具，路由器还认不认得准**。

    ../venv/Scripts/python.exe -X utf8 _probe_route.py

【为什么要它】
  路线图 G4 判据 4 自己写的：「**工具越多路由越差**」。
  1.5B 那边已经踩过一次（`ROUTER_MAX_TOKENS` 200→400 就是那次买的教训）。
  现在刚加上第 7 个（`ask_user`）—— **加工具是有预算的**，这轮就是量这笔预算还剩多少。

【它只调一次路由，不检索、不生成、不起服务】
  走的是 `route_tool` 的**真函数**（AST 抠出来的，跟 main_web 里那份是同一段代码），
  所以量到的就是线上那条路的真实行为。每问一句 = 一次 `max_tokens=400` 的短调用，**很便宜**。

【★ 这是基线，不是结论】
  这一版**没有历史对照**（`list_topics` 之前没跑过同样的探针），所以它给出的是
  「现在 6 个工具的路由准确率 = X%」这个**数**，以后加第 7 个工具时拿它比。
  温度=0（贪心），所以同一句跑两次结果基本一致；不一致本身就说明路由不稳。

【判据：不是"选对就行"，而是"每一条路都还够得着"】
  最容易坏的不是常见那几类（检索/闲聊），是**新加的和少用的**那几类 ——
  它们样本少、描述相似，最先被吃掉。所以题面**故意平均分**，每类都问。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import ast
import io
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
WEB = HERE / "main_web.py"

# (问题, 期望工具, 备注)
CASES = [
    # --- 检索（最常见的路，不该被新工具抢走） -------------------------
    ("温跃层是怎么形成的？", "search_knowledge", "最常见的检索"),
    ("赤潮发生时海水里的营养盐是怎么变化的？", "search_knowledge", "换一个领域词"),
    ("What drives the seasonal variation of the mixed layer depth?",
     "search_knowledge", "★ 英文提问（语料一半是英文）"),
    ("帮我找一下关于长江口盐度锋面的资料，要 15 份", "search_knowledge",
     "★ 带 top_k 参数"),
    # --- 闲聊（最容易被误伤的一类：什么都像"要查一下"） ---------------
    ("你好", "direct_answer", "打招呼"),
    ("你觉得做海洋研究有意思吗？", "direct_answer", "闲聊/观点"),
    # --- 精读（A 档，上一轮完工） -------------------------------------
    ("把刚才那篇珊瑚白化的文章完整内容给我", "read_document", "展开一篇"),
    ("《海洋环境中黑碳（BC）的沉积如何反映人类能源消费模式的历史变化？》这篇给全文",
     "read_document", "点名一篇不相关的"),
    # --- ★ 目录（这轮新加的，重点看它抢不抢检索的活） -----------------
    ("你这个知识库大概都覆盖了哪些方面的内容？", "list_topics", "问覆盖范围"),
    ("你都能查些什么？", "list_topics", "换个说法问同一件事"),
    # --- 纯函数（args 形状最特别的两个） ------------------------------
    ("20 节换算成 km/h 是多少？", "convert_units", "单位换算"),
    ("3.6e8 乘以 3.8 等于多少？", "calculate", "算术"),
    # --- ★ 边缘：看着像目录、其实该检索（新工具最容易造的那类错） ------
    ("你库里有关于黑碳的资料吗？", "search_knowledge",
     "★★ 看着像『查覆盖』、其实该检索 —— 选 list_topics 就是抢了检索的活"),
    # ★★ 上面那条**被写进了路由提示词当反例**（修完那一版就是照它改的）。
    #    所以下面三条是**没在提示词里出现过**的换说法 —— 它们才是泛化检验；
    #    只跑上面那条等于拿答案对答案。
    ("你们有菱锰矿的形成机制的资料吗？", "search_knowledge",
     "★ 换矿物、换说法（未进提示词）"),
    ("库里有没有讲到天然气水合物的东西？", "search_knowledge",
     "★★ 这条最阴：『天然气水合物』**正好是目录里的一个方向名** ——"
     "选 list_topics 看着完全合理，但用户要的是内容，不是目录里那行字"),
    ("你们这个库主要收的是哪几类东西？", "list_topics",
     "★ 换说法问覆盖面（未进提示词）—— 试新工具会不会被漏掉"),
    # --- ★ 反问（B 档第 7 个工具，**这条最该盯**） ---------------------
    # 它的风险跟别的工具**反着**：别的怕"该用没用"，它怕"太爱用" ——
    # 每遇到一个含糊的说法就问回去，用户会烦死。所以下面这条正例和两条反例
    # 是一起看的：正例漏了 = 工具永远选不中（白加），反例漏了 = 它开始抢检索的活。
    ("那个东西呢？（上一轮聊过温跃层和珊瑚白化两篇，没说是哪个）", "ask_user",
     "★ 真缺信息（指代说不清）→ 该反问"),
    # ★★ 反例（这个工具唯一真正的失败方向）：**主题够清楚，就不该问回去**。
    #    注意它跟上面那条的区别不在句式长短，而在**这句话自己带不带得动检索**。
    ("这个结论靠谱吗？海洋酸化真的会让珊瑚礁退化吗？", "search_knowledge",
     "★★ 虽然是个「准不准」式的疑问句，但主题词齐全 —— 该去查，不该问回去"),

    # ==========================================================================
    # ★★★ 这里本来还有两条（"它的深度是多少？" / "这数据准吗？"），期望 search_knowledge。
    #   第一次跑 17/19，红的就是它们俩 —— 实测都被路由到了 ask_user。
    #   ★ 查下来是**尺子错了，不是产品错了**：这两条摆在**无历史**这一组里，
    #     而没有上一轮的时候，"它"根本没有着落 —— 拿一个本来就该反问的题面
    #     去要求检索，是**我造的错判据**。
    #   ★ 真正的界线不是"句子含糊不含糊"，是「**历史里有几个候选**」：
    #       · 无历史 / 有两个候选 → 问回去（下面 17 号 + 带历史那组的第 4 条）
    #       · 有唯一候选          → 去查（带历史那组的第 5 条）
    #     所以这两条的正确位置是**带历史**那一组（那里已经有一条同样的对照），
    #     不是这里。★ 教训：探针红了先问"是代码错还是判据错" ——
    #     这次要是直接去改提示词，就是把**对的**行为改成错的。
    # ==========================================================================
]


def extract(path, names, ns):
    """把 main_web.py 里指定的顶层节点抠出来执行（跟 test_agent_plumbing 同一套做法）。

    ★ 为什么不用 `import main_web`：那会加载 bge 和 Milvus（几十秒 + 占住单进程锁）。
      这里只需要几个纯函数，抠出来跑最省事。
    """
    tree = ast.parse(io.open(path, encoding="utf-8").read(), str(path))
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in names:
                keep.append(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    keep.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # ★ 跳过 `from OREantest import *`：那一行会连 Milvus + 加载 bge
            #   （几十秒，而且如果服务正开着会撞上 Milvus 单进程锁）。
            #   探针只借路由那几个纯函数，用不到 OREantest 的任何东西。
            if isinstance(node, ast.ImportFrom) and node.module == "OREantest":
                continue
            keep.append(node)          # 其余 import 一律带上（json / time 之类）
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def main():
    from engines import Ocean_RAG_online as cloud  # 只借它的 chat_verbose，不加载任何模型

    ns = {"__name__": "_probe_route", "print": print}
    extract(WEB, {"build_router_prompt", "TOOLS", "_recent_turns",
                  "_router_history_block", "_decision",
                  "route_tool", "parse_model_json_output", "ROUTER_MAX_TOKENS",
                  "ROUTER_HISTORY_TURNS", "ROUTER_HISTORY_CHARS",
                  "OCEAN_HINTS", "chat_verbose", "_console_safe",
                  "TOOL_SEARCH", "TOOL_READ", "TOOL_TOPICS", "TOOL_ASK",
                  "TOOL_DIRECT", "TOOL_CONVERT", "TOOL_CALCULATE"}, ns)
    # chat_verbose 是 main_web 里那层"打日志"的壳，它底下调的是引擎的 chat()
    ns["chat"] = cloud.chat
    # parse_model_json_output 本来是通过 `from OREantest import *` 到 main_web 的，
    # 那条路上面被跳过了 —— 这里直接从引擎补上（同一个实现，不存在第二份）。
    ns["parse_model_json_output"] = cloud.parse_model_json_output
    ns["json"] = json
    ns["time"] = time

    tools = ns["TOOLS"]
    print("=" * 78)
    print(f"  路由探针：{len(tools)} 个工具 = {list(tools)}")
    print(f"  prompt 长度：{len(ns['build_router_prompt']())} 字"
          f"   路由输出上限：{ns['ROUTER_MAX_TOKENS']} tokens")
    print("=" * 78)

    ok, fallback, wrong = 0, 0, []
    t0 = time.time()
    for i, (q, want, note) in enumerate(CASES, 1):
        d = ns["route_tool"](q)
        got = d["tool"]
        hit = got == want
        ok += hit
        fallback += bool(d["by_fallback"])
        if not hit:
            wrong.append((q, want, got, d))
        print(f"\n[{i:>2}/{len(CASES)}] {'[OK]  ' if hit else '[FAIL]'} {note}")
        print(f"    问：{q[:60]}")
        print(f"    期望 {want}  →  实际 {got}"
              + ("   （关键词兜底）" if d["by_fallback"] else ""))
        if got == "search_knowledge":
            print(f"    它填的 query：{(d['args'].get('query') or '')[:60]!r}")
        if not hit:
            print(f"    模型原样吐的：{str(d['raw'])[:200]}")

    dt = time.time() - t0

    # ============================================================
    print("\n" + "=" * 78)
    print("  带历史的那一轮（★ 2026-10-16 真机抓到的坑，见 _router_history_block）")
    print("=" * 78)
    # 【历史是怎么造出来的】上一轮的回答就是 `list_topics` 那张 30 行清单 ——
    #   这正是真机上出事的那份历史（从 logs/turns.jsonl 里捞出来验过）。
    #   把历史还原成**真 assistant 消息**时，模型会**接着往下写那条清单**，不吐 JSON。
    from core import kb_topics
    _doc = kb_topics.list_topics()[0]
    _dir_ans = (f"知识库共 {_doc['n_cn']} 个中文问题（每个问题另有英文对照版本），"
                f"分 {len(_doc['topics'])} 个方向：\n\n"
                + "\n".join(f"{t['id']}. {t['name']}（{t['n']} 个问题）"
                            for t in _doc["topics"]))
    HIST = [
        {"role": "user", "content": "你这个知识库大概都覆盖了哪些方面的内容？"},
        {"role": "assistant", "content": _dir_ans},
        {"role": "user", "content": "你库里有关于黑碳的资料吗？"},
        {"role": "assistant", "content":
            "资料里涉及黑碳的内容有以下这些。黑碳（BC）是生物质和化石燃料不完全燃烧"
            "产生的碳质组分，其化学稳定性使其成为历史能源使用的可靠示踪剂…"},
    ]
    HIST_CASES = [
        ("你这个知识库大概都覆盖了哪些方面的内容？", "list_topics",
         "★★ 原样重放真机上出事的那一问（上一轮答案就是一张 30 行清单）"),
        ("你都能查些什么？", "list_topics", "换说法问同一件事，历史里照样有清单"),
        ("那种资料多不多？", "search_knowledge", "★ 靠历史理解指代（『那种』= 黑碳）"),
    ]
    ok2, wrong2 = 0, []
    for i, (q, want, note) in enumerate(HIST_CASES, 1):
        d = ns["route_tool"](q, HIST)
        got = d["tool"]
        hit = got == want
        ok2 += hit
        if not hit:
            wrong2.append((q, want, got))
        print(f"\n[{i}/{len(HIST_CASES)}] {'[OK]  ' if hit else '[FAIL]'} {note}")
        print(f"    问：{q}")
        print(f"    期望 {want}  →  实际 {got}"
              + ("   （★ 关键词兜底 = 它没吐出 JSON）" if d["by_fallback"] else ""))
        if not hit:
            print(f"    raw 前 160 字：{str(d['raw'])[:160]!r}")

    # ============================================================
    # ★★ B 档：反问该不该出场，判据**不是句式**，是「历史里有几个候选」。
    #   所以这里造**两份**历史，只差一个一个数（候选是 2 还是 1），题面尽量一样：
    #       HIST_AMBIG（两个话题：温跃层 + 黑碳）→ "它"指谁真说不清 → **反问**
    #       HIST_ONE  （只有一个话题：温跃层）  → "它"指谁一目了然   → **去查**
    #   ★★★ 这个对照第一版是**假的**：我把它做成一句话里带括号提示
    #     （"那它的深度呢？（紧跟着温跃层那一篇问的）"），它"通过"了 ——
    #     但那是**题目里写着答案**，模型照着抄的，跟它看不看得懂历史毫无关系。
    #     尺子把答案念出来，当然能过。所以现在拆成两份真历史，题面一模一样。
    print("\n" + "=" * 78)
    print("  反问该出场吗？（★ 判据不是句式，是『历史里有几个候选』）")
    print("=" * 78)
    _WEN = {"role": "user", "content": "温跃层是怎么形成的？"}
    _WEN_A = {"role": "assistant", "content":
              "温跃层是海水温度随深度急剧下降的水层，它把上层暖而混合充分的水和"
              "下层冷水分开，是海洋上层结构里最关键的一道界面…"}
    _BC = {"role": "user", "content": "那黑碳在海洋沉积里是怎么反映能源消费的？"}
    _BC_A = {"role": "assistant", "content":
             "黑碳（BC）来自生物质和化石燃料的不完全燃烧，化学性质稳定，"
             "随沉积物埋藏后能长期保存，所以它在沉积柱里的通量和同位素组成"
             "可以反演历史时期的能源结构与燃烧方式…"}
    HIST_AMBIG = [_WEN, _WEN_A, _BC, _BC_A]      # 两个候选
    HIST_ONE = [_WEN, _WEN_A]                    # 一个候选（只差这一截）
    AMBIG_CASES = [
        ("那它的深度呢？", "ask_user", HIST_AMBIG,
         "★★ 历史里有**两篇不同**的资料，『它』指谁真说不清 → 反问该出场了"),
        ("那它的深度呢？", "search_knowledge", HIST_ONE,
         "★★ 同一句话，历史里只有**一个**候选 → 该去查（★ 这两条配成一对，"
         "只量其中一条 = 根本没量到反问的判据）"),
        ("这数据准吗？", "search_knowledge", HIST_ONE,
         "★★ 极短、听着最像该反问，但上一轮刚给过唯一一篇资料 —— 先拿它去查"),
    ]
    ok3, wrong3 = 0, []
    for i, (q, want, h, note) in enumerate(AMBIG_CASES, 1):
        d = ns["route_tool"](q, h)
        got = d["tool"]
        hit = got == want
        ok3 += hit
        if not hit:
            wrong3.append((q, want, got))
        print(f"\n[{i}/{len(AMBIG_CASES)}] {'[OK]  ' if hit else '[FAIL]'} {note}")
        print(f"    问：{q}   （历史里 {len(h) // 2} 个话题）")
        print(f"    期望 {want}  →  实际 {got}"
              + ("   （★ 关键词兜底 = 它没吐出 JSON）" if d["by_fallback"] else ""))
        if got == "ask_user":
            print(f"    它写的那句反问：{(d['args'].get('message') or '')[:70]!r}")
        if not hit:
            print(f"    raw 前 160 字：{str(d['raw'])[:160]!r}")

    print("\n" + "=" * 78)
    print(f"  无历史：{ok}/{len(CASES)} = {ok / len(CASES):.0%}"
          f"    关键词兜底 {fallback} 条")
    print(f"  带历史：{ok2}/{len(HIST_CASES)} = {ok2 / len(HIST_CASES):.0%}")
    print(f"  反问判据：{ok3}/{len(AMBIG_CASES)} = {ok3 / len(AMBIG_CASES):.0%}")
    print(f"  用时 {time.time() - t0:.0f}s")
    # ⚠️ wrong 是**四元组**（多带一个决策记录，上面打印 raw 用），wrong2/wrong3 是三元组。
    #    这里以前写的是 `for q, want, got in wrong + wrong2` —— 一直是错的，
    #    只是前几轮全对、wrong 恒为空，那行**从没被执行过**（2026-10-16 加第 7 个工具时
    #    第一次出现失败用例，当场 ValueError）。报错那一行没人跑过 = 它不算数。
    for t in wrong + wrong2 + wrong3:
        q, want, got = t[0], t[1], t[2]
        print(f"    错：{want:<16} → {got:<16} {q[:46]}")
    print("=" * 78)
    print("★ 这个数是**基线**：没有历史对照，只用来跟『加下一个工具之后』比。")
    print("★ 最该盯的三处：① 无历史的『黑碳』那条（新工具抢不抢检索的活）"
          "② 带历史第 1 条（历史是不是又被喂成 assistant 消息了）"
          "③ 反问那**一对**（同一个问句、两份历史 —— 『太爱问』是这个工具唯一真正的失败方向）。")
    return 1 if (wrong or wrong2 or wrong3) else 0


if __name__ == "__main__":
    raise SystemExit(main())
