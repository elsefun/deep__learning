# -*- coding: utf-8 -*-
"""E2/E3 长期记忆的尺子（**不连模型、不连 Milvus、不起服务**，几秒出结果）。

  ../venv/Scripts/python.exe -X utf8 test_memory.py     # 退出码 0 = 全绿，可当门禁

★ 这里量的是**记忆这套机器**（解析 / 落盘 / 增删 / 召回逻辑 / "读只有一处出口"这条纪律），
  不量两件只有真模型才量得动的事：
    · "抽得准不准" → eval_memory.py（人工样本 × 真 DeepSeek，要联网要花钱）
    · "召回的分数和阈值对不对" → eval_recall.py（真 bge，离线几秒）
  三个文件的分工**故意**是这么切的：没有模型也要能当门禁跑的，和"必须花钱/必须真模型
  才能跑的"不该塞进同一个文件 —— 混在一起的结果一定是"没网就不跑"，然后它就永远不跑了。
  ★ 本节用**假编码器**（固定方向的向量）测召回：要验的是"排序/阈值/隔离/锁纪律"这些
    **逻辑**，不是"bge 的分准不准" —— 后者是 eval_recall.py 的事。

⚠️ 这个文件的价值全在"能当门禁"上：结尾必须 `sys.exit(1 if fails else 0)`。
   test_agent_plumbing.py 就漏了这一行，退出码永远是 0，白当了好几年的门禁。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import ast
import copy
import json
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from core import memory_store
from core.memory_store import MemoryStore, parse_extraction, build_extract_messages, EXTRACT_SYSTEM

BASE = Path(__file__).resolve().parent.parent
fails = []


def _safe(text) -> str:
    """打印前压成 GBK 能显示的样子（中文 Windows 控制台）——
    断言失败时 extra 里会带模型输出，直接 print 会把"测试失败"变成"测试崩了"。"""
    return str(text).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


print("=== 0. 语法编译 ===")
for f in ("core/memory_store.py", "main_web.py"):
    try:
        compile(Path(BASE / f).read_text(encoding="utf-8"), f, "exec")
        check(f"{f} 语法通过", True)
    except SyntaxError as e:
        check(f"{f} 语法通过", False, f"{e.lineno}: {e.msg}")

# ============================================================
print("\n=== 1. parse_extraction：模型实际会吐出来的几种形状 ===")
# 这几种**都是模型的实际行为，不是假想**（跟 agent_tools 里"不用 eval 实现
# 计算器"同一种态度：模型输出是不可信输入，边界得自己兜）。
_cases = [
    ("标准形状", '{"memories": [{"text": "用户在写毕设", "kind": "fact"}]}',
     [{"text": "用户在写毕设", "kind": "fact"}]),
    ("套了 markdown 围栏",
     '```json\n{"memories": [{"text": "显卡只有 4GB", "kind": "constraint"}]}\n```',
     [{"text": "显卡只有 4GB", "kind": "constraint"}]),
    ("前后带了废话",
     '好的，这是提取结果：{"memories": [{"text": "用户在做 RAG", "kind": "goal"}]} 希望有帮助！',
     [{"text": "用户在做 RAG", "kind": "goal"}]),
    ("直接吐裸数组（省了 memories 那层）",
     '[{"text": "用户是学生", "kind": "fact"}]',
     [{"text": "用户是学生", "kind": "fact"}]),
    ("条目写成裸字符串（没有 text/kind 包装）",
     '{"memories": ["用户在写毕设"]}',
     [{"text": "用户在写毕设", "kind": "fact"}]),
]
for _name, _raw, _want in _cases:
    check(f"解析得动：{_name}", parse_extraction(_raw) == _want, parse_extraction(_raw))

check("空 / None / 空白 → 空列表，不抛",
      parse_extraction("") == [] and parse_extraction(None) == []
      and parse_extraction("   ") == [])
check("合法的空记忆（模型说没什么可记的）→ 空列表",
      parse_extraction('{"memories": []}') == [])

# ============================================================
print("\n=== 2. parse_extraction：解析不了就认输，**不许瞎猜** ===")
# 记忆是"宁可漏记不可记错"的东西 —— 半截 JSON 里"救"出来的字段没人验过，
# 而它会一直留在文件里污染以后每一轮。
check("★ 模型胡言乱语（压根没有 JSON）→ 空列表",
      parse_extraction("我觉得这段话里有很多值得记住的东西。") == [])
check("★ 半截 JSON（截断了）→ 空列表，不从残骸里抠东西",
      parse_extraction('{"memories": [{"text": "用户在写毕') == [])
check("★ 截断的数组 → 空列表", parse_extraction('[{"text": "用户在做 RAG"') == [])
check("★ 顶层是字符串 / 数字 → 空列表",
      parse_extraction('"用户在写毕设"') == [] and parse_extraction("42") == [])

_chaos = parse_extraction('{"memories": [{"text": "", "kind": "fact"},'
                          ' {"kind": "fact"}, {"text": "   ", "kind": "fact"},'
                          ' 42, null, {"text": "唯一一条真的", "kind": "fact"}]}')
check("★ 空 text / 缺 text / 非字典的条目全部丢掉，只留真的那条",
      _chaos == [{"text": "唯一一条真的", "kind": "fact"}], _chaos)

_dupes = parse_extraction('{"memories": [{"text": "同一句话", "kind": "fact"},'
                          ' {"text": "同一句话", "kind": "goal"}]}')
check("★ 同一批里重复的文本只留一条（模型常把一件事说两遍）",
      len(_dupes) == 1, _dupes)

_badkind = parse_extraction('{"memories": [{"text": "用户在写毕设", "kind": "心情"}]}')
check("★ 认不出来的 kind 归到 fact（内容比标签值钱，标签错了 cat 时一眼能看见）",
      _badkind == [{"text": "用户在写毕设", "kind": "fact"}], _badkind)

_many = parse_extraction(json.dumps({"memories": [{"text": f"第{i}条", "kind": "fact"}
                                                  for i in range(10)]}))
check(f"★ 一轮最多记 {memory_store.MAX_PER_TURN} 条（模型偶尔会拆出一堆边角料）",
      len(_many) == memory_store.MAX_PER_TURN, len(_many))

# ============================================================
print("\n=== 3. 抽取提示词：几条**配对约束**必须在（B-5：单向约束必被过度执行）===")
# 这些不是"检查有没有写"，是**防有人日后改提示词时把配对的另一半删掉**。
# 只留"要抽取"不留"没有就返回空"，模型会为了有产出硬凑；
# 只留"别记知识"不留类别，模型不知道记什么。删掉任何一条这个功能就开始记错东西，
# 而它**不会报错**（这正是最该被钉住的地方）。
check("★ 提示词里写着「没有就返回空」—— 没有它模型会硬凑",
      "空数组" in EXTRACT_SYSTEM and '{"memories": []}' in EXTRACT_SYSTEM)
check("★ 提示词里写着「不许记知识库能查到的」（否则记忆库会变成第二个知识库）",
      "知识库" in EXTRACT_SYSTEM)
check("★ 提示词里写着「不许记你自己推测的」（模型推断 = 污染的源头）",
      "推测" in EXTRACT_SYSTEM)
check("★ 提示词里写着「宁可漏记，不可记错」—— 整件事的主基调",
      "宁可漏记" in EXTRACT_SYSTEM)
check("★ 四个 kind 一个不少（少一个，那类信息就永远进不来）",
      all(k in EXTRACT_SYSTEM for k in memory_store.KINDS), memory_store.KINDS)
check("★ 说了最多 3 条（跟 MAX_PER_TURN 对得上，不能各说各的）",
      str(memory_store.MAX_PER_TURN) in EXTRACT_SYSTEM, memory_store.MAX_PER_TURN)

# ============================================================
print("\n=== 4. build_extract_messages：喂进去的形状 ===")
_msgs = build_extract_messages("我在做海洋方向的毕设", "好的，海洋方向……")
check("两条：system + user", [m["role"] for m in _msgs] == ["system", "user"], _msgs)
check("system 就是 EXTRACT_SYSTEM 本身（没有第二份实现）",
      _msgs[0]["content"] == EXTRACT_SYSTEM)
check("user 里带上了这一轮的问题", "海洋方向的毕设" in _msgs[1]["content"])
_long = build_extract_messages("q", "回" * 5000)
check("超长回答被截断（抽取要的信息在问题里，回答只是语境）",
      len(_long[1]["content"]) < memory_store.MAX_ANSWER_CHARS + 50,
      len(_long[1]["content"]))

# ============================================================
print("\n=== 5. 仓库：增 / 查 / 删 ===")
_tmp = Path(tempfile.mkdtemp()) / "mem.jsonl"
st = MemoryStore(_tmp)
check("空仓库 list() 是空的", st.list() == [])
_m1 = st.append("u1", "用户在写海洋方向的毕设", "fact", source_turn="T1")
_m2 = st.append("u2", "显卡只有 4GB", "constraint", source_turn="T2")
check("append 返回了 id", bool(_m1) and bool(_m2) and _m1 != _m2, (_m1, _m2))
check("★ 归属分得开：list('u1') 只看到自己的",
      [m["text"] for m in st.list("u1")] == ["用户在写海洋方向的毕设"], st.list("u1"))
check("不传 uid 就是全部", len(st.list()) == 2, st.list())
check("★ 每条都带 source_turn（能追回原始那一轮）",
      st.list("u1")[0]["source_turn"] == "T1", st.list("u1")[0])
check("空文本不记（免得文件里全是空行）", st.append("u1", "   ", "fact") == "")
check("删一条返回 True", st.delete(_m1) is True)
check("删不存在的返回 False（不是错误）", st.delete("压根没这个id") is False)
check("删完之后真的没了", st.list("u1") == [], st.list("u1"))

# ============================================================
print("\n=== 5b. ★ 去重：同一件事说两遍只留一条（2026-10-14 加）===")
# 为什么这一节非有不可：`RECALL_TOP_N = 3`。两条一样的记忆会**同时被注入**，
# 一口吃掉 3 个记忆槽里的 2 个 —— 重复不是"文件难看"，它**直接挤掉别的记忆**。
# 为什么会重复：抽取只喂了当轮的 question + answer，**没喂历史**（那是当时故意的设计），
# 所以它根本不知道"这件事上周已经记过了"。防线只能加在写入这一侧。

# ---- 归一化函数本身：哪些算"同一句话"，哪些**不算** ----
# ★ 全角空格统一定义成这一个常量，**不散在各处写字面量**：字面量在编辑器里
#   跟普通空格长得一模一样，以后谁动那一行都会以为它是个普通空格，这条测试就
#   莫名其妙地红了。chr(0x3000) 是纯 ASCII 源码，"看不见"这个风险直接归零。
_FW = chr(0x3000)
# 它在编辑器里看不见，所以让它自证一下 —— 没有这一条，上面那行被人手滑改成
# 普通空格（或者被某个工具"顺手规范化"）时，下面那组断言会红在一个看不出原因的地方。
check("★ 上面那个常量确实是全角空格 U+3000", _FW == chr(0x3000), repr(_FW))
_prs = [
    ("逐字一样",              "用户的电脑只有 4GB 显存", "用户的电脑只有 4GB 显存", True),
    ("首尾空白",              "  只有 4GB 显存  ",       "只有 4GB 显存",           True),
    ("中间连着两个空格",      "只有  4GB 显存",          "只有 4GB 显存",           True),
    ("全角空格当空白",        f"只有{_FW}4GB 显存", "只有 4GB 显存",           True),
    ("ASCII 大小写",          "只有 4gb 显存",           "只有 4GB 显存",           True),
    # ★ 下面两条**故意判不等** —— 去重的底线是"宁可漏，不可错"：
    #   漏一个重复只是文件里多一行、看得见；合错了是**静默丢数据**，看不见。
    ("把空格整个删掉",        "只有4GB显存",             "只有 4GB 显存",           False),
    ("标点不同",              "只有 4GB 显存。",         "只有 4GB 显存",           False),
    ("换了个说法（同义）",    "用户显存只有 4GB",        "用户的电脑只有 4GB 显存", False),
]
for _name, _a, _b, _want in _prs:
    check(f"norm_key：{_name} → {'算同一条' if _want else '不算同一条'}",
          (memory_store.norm_key(_a) == memory_store.norm_key(_b)) is _want,
          (memory_store.norm_key(_a), memory_store.norm_key(_b)))
check("norm_key 空 / None 都不炸（返回空串）",
      memory_store.norm_key("") == "" and memory_store.norm_key(None) == "")

_dtmp = Path(tempfile.mkdtemp()) / "dedup.jsonl"
dst = MemoryStore(_dtmp)

# ---- 同一 uid、同一句话 → 只留一条 ----
_d1 = dst.append("du", "用户的电脑只有 4GB 显存", "constraint", source_turn="D1")
_d2 = dst.append("du", "用户的电脑只有 4GB 显存", "constraint", source_turn="D2")
check("★ 同一句话记两遍，库里只有一条", len(dst.list("du")) == 1, dst.list("du"))
check("★ 第二次 append 返回 \"\"（= 什么都没存）", _d1 and _d2 == "", (_d1, _d2))
check("留下的是**先写**的那条（source_turn 还是 D1）",
      dst.list("du")[0]["source_turn"] == "D1", dst.list("du")[0])

_lines_before = len(_dtmp.read_text(encoding="utf-8").splitlines())
dst.append("du", "  用户的电脑只有4GB显存 ", "fact", source_turn="D3")
check("★ 归一只抹写法：把空格整个删掉算**两条**（漏一个重复，无害）",
      len(dst.list("du")) == 2, dst.list("du"))
dst.append("du", f"用户的电脑只有{_FW}4gb{_FW}显存", "constraint", source_turn="D4")
check("★ 但折空白 + 小写之后能拦住的，要拦住（D4 是 D1 的另一种写法）",
      len(dst.list("du")) == 2, dst.list("du"))
check("★ 重复时**磁盘一个字节都没动**",
      len(_dtmp.read_text(encoding="utf-8").splitlines()) == _lines_before + 1,
      _dtmp.read_text(encoding="utf-8"))

# ---- 文本相同但 kind 不同：算重复，保留先写那条的 kind ----
_d5 = dst.append("du", "用户的电脑只有 4GB 显存", "fact", source_turn="D5")
# ★ 这里用 norm_key 比，**不用 startswith**：库里现在还躺着 D3（「用户的电脑只有4GB显存」，
#   没空格那条），startswith("用户的电脑") 会把它一起捞进来，断言就变成在量别的东西了。
_key0 = memory_store.norm_key("用户的电脑只有 4GB 显存")
_kinds = [m["kind"] for m in dst.list("du") if memory_store.norm_key(m["text"]) == _key0]
check("★ 文本相同、kind 不同也算重复（first wins，保留先写的 constraint）",
      _d5 == "" and _kinds == ["constraint"], (_d5, _kinds))

# ---- 归属隔离：别人的同一句话是**两件事** ----
dst.append("other", "用户的电脑只有 4GB 显存", "constraint", source_turn="O1")
check("★ 不同 uid 的相同文本，两条都要在（去重不许跨人删数据）",
      len([m for m in dst.list() if m["text"] == "用户的电脑只有 4GB 显存"]) == 2,
      dst.list())

# ---- ★★ 这一节最值钱的一条：把"不做语义去重"钉成不变式 ----
# 2026-10-14 实测（bge-small-zh，跟线上同一个编码器）：真实库里 6 条两两算余弦 ——
#   0.775  「用户正在写毕业论文」/「用户即将毕业，正在找工作」  ← 两件**不同的**事
#   0.615  「用户正在写毕业论文」/「用户下周要参加答辩」        ← 两件**不同的**事
#   1.000  「用户的电脑只有 4GB 显存」× 2                     ← 唯一的真重复
# 0.775 比召回标定里正样本的最低分（0.448）**还高** —— 也就是说"两件不同的事"在向量空间里
# 比"一条该被召回的命中"还要像。**谁哪天想给去重加一层向量相似度，先把这条测试跑红再说。**
for _a, _b in [("用户正在写毕业论文", "用户即将毕业，正在找工作"),
               ("用户正在写毕业论文", "用户下周要参加答辩"),
               ("用户是做海洋遥感方向的", "用户在做海洋遥感方向的毕设")]:
    check(f"★★ 不合并两件不同的事：「{_a}」vs「{_b}」",
          memory_store.norm_key(_a) != memory_store.norm_key(_b))


# ---- 去了重之后，3 个召回槽位不会被同一个事实白吃掉 ----
class _FlatEnc:
    """假编码器：所有向量同方向 → 每条的分数都是 1.0，谁都会被召回。
    专门用来量"**槽位**"这一件事（分准不准是 eval_recall.py 的事）。"""

    def __call__(self, texts):
        return np.ones((len(texts), 4), dtype="float32")


_slots = Path(tempfile.mkdtemp()) / "slots.jsonl"
sst = MemoryStore(_slots)
for _i in range(3):                                   # 同一句话硬塞三遍
    sst.append("su", "用户的电脑只有 4GB 显存", "constraint", source_turn=f"S{_i}")
sst.append("su", "用户正在写毕业论文", "goal")
sst.append("su", "用户是做海洋遥感方向的", "fact")
_hits = sst.recall("su", "随便问一句", encode=_FlatEnc(), min_score=0.5)
check("★ 硬塞三遍之后库里只有 3 条（不是 5 条）", len(sst.list("su")) == 3, sst.list("su"))
check("★★ 3 个召回槽位装的是 3 件**不同的事**，而不是同一条的三份",
      len(_hits) == 3 and len({h["text"] for h in _hits}) == 3,
      [h["text"] for h in _hits])

# ============================================================
print("\n=== 6. 仓库：进程重启不丢（replay）===")
# ★ 这条是"文件才是真源"的证据：新开一个 store 读同一个文件，内容必须一致。
st2 = MemoryStore(_tmp)
check("★ 换一个实例读同一个文件，内容一致（重启不丢）",
      st2.list() == st.list(), (st2.list(), st.list()))
check("★ 重写过的文件没有残留（删掉的条目真的不在文件里了）",
      _m1 not in _tmp.read_text(encoding="utf-8"), _tmp.read_text(encoding="utf-8"))
check("文件行数 == 活着的条目数（一行一条，没有墓碑行）",
      len([l for l in _tmp.read_text(encoding="utf-8").splitlines() if l.strip()]) == len(st.list()))

# ============================================================
print("\n=== 7. 仓库：坏文件不许让服务起不来 ===")
_bad = Path(tempfile.mkdtemp()) / "bad.jsonl"
_bad.write_text('{"id": "a1", "uid": "u", "text": "好的一条", "kind": "fact"}\n'
                '这不是 JSON，是半截文件\n'
                '\n'
                '{"id": "a2", "text": "缺 uid 但有 id 和 text，收"}\n'
                '{"uid": "u", "text": "缺 id —— 删都删不掉，不收"}\n',
                encoding="utf-8")
std = MemoryStore(_bad)
check("★ 坏行跳过、不抛，好的那几条照样读进来",
      [m["text"] for m in std.list()] == ["好的一条", "缺 uid 但有 id 和 text，收"],
      std.list())
check("文件压根不存在也不炸（第一次跑就是这种情况）",
      MemoryStore(Path(tempfile.mkdtemp()) / "还没有这个文件.jsonl").list() == [])

# ============================================================
print("\n=== 8. 仓库：并发写一条不丢 ===")
# 端点跑在线程池里，多个请求真并发 —— 跟 session.py 那条同理。
_ctmp = Path(tempfile.mkdtemp()) / "conc.jsonl"
cst = MemoryStore(_ctmp)
N = 40


def _writer(i):
    cst.append("u-conc", f"第 {i} 条", "fact", source_turn=f"T{i}")


_ths = [threading.Thread(target=_writer, args=(i,)) for i in range(N)]
for t in _ths:
    t.start()
for t in _ths:
    t.join()
check(f"★ {N} 个线程同时写，一条不丢", len(cst.list()) == N, len(cst.list()))
check("★ 重新读盘也是 N 条（文件里没写花）", len(MemoryStore(_ctmp).list()) == N,
      len(MemoryStore(_ctmp).list()))
_texts = {m["text"] for m in cst.list()}
check("每条的内容都没串（不是 40 条一样的）", len(_texts) == N, len(_texts))

# ============================================================
print("\n=== 9. ★ E3 的纪律：读只有一处出口 ===")
# ★★ 这一节是整个 E3 最重要的断言。
#    E2 那一版钉的是"只写不读"（现在已作废：观察期过了，E3 就是要读）。
#    新不变式是**读只有一处出口**：`memories.recall` 只准出现在 `memory_context` 里。
#    为什么是这条：读取一旦散开，就会出现"有的路有记忆、有的路没有" ——
#    它不报错、不崩溃，只是"这个功能有时候不灵"，属于最难查的那一类；
#    而且散出去的那一份多半**绕过了阈值**（= 什么记忆都往 prompt 里塞）。
#    ★ 用 AST 而不是正则：正则只能看"出现过没有"，分不出**调用点在哪个函数里** ——
#      而这里要钉的恰恰是"在哪个函数里"。
# ★ 2026-12 重构：记忆的读写实现搬到了 app/services/memory.py，
#   所以这里扫"整个源码树"，而不是只扫 main_web.py。
_SRC_PATHS = [BASE / "main_web.py"] + sorted((BASE / "app").rglob("*.py"))
_main_src = "\n".join(p.read_text(encoding="utf-8") for p in _SRC_PATHS if p.exists())


def _mem_calls(src):
    """返回 [(方法名, 所在函数名, 行号)]，只认 `memories.<方法>(` 这种真调用。"""
    out = []

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, child.name)
            else:
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                        and isinstance(child.func.value, ast.Name)
                        and child.func.value.id == "memories"):
                    out.append((child.func.attr, fn, child.lineno))
                walk(child, fn)
    walk(ast.parse(src), "<模块级>")
    return out


_calls = _mem_calls(_main_src)
_attrs = sorted({a for a, _, _ in _calls})
# ★★ F 阶段（2026-10-14）在这里**放宽了一处**，同时**收窄回来** —— 见下面两条。
#    放宽：白名单多了 `list`。画像抽取（_extract_profile）要把**已有的长期记忆**
#    喂进提示词，防它把同一件事又抽一遍记进画像（用户选定的「记忆让路」方向）。
#    那条路要的是"全部记忆"，而 recall 只给"跟这句话最相关的几条" —— 拿不到全部。
check("★ 全部源码里，对 memories 只调 append（写）/ recall（读）/ list（喂抽取器）三种",
      _attrs == ["append", "list", "recall"], _attrs)
_recall_spots = [(fn, ln) for a, fn, ln in _calls if a == "recall"]
# ★ 先确认"确实有一处" —— 否则哪天有人把 recall 整个删掉，下面那条 all() 会**空集合为真**，
#   一个已经没有记忆功能的项目照样全绿。
check("★ 确实存在且只存在一处 recall 调用", len(_recall_spots) == 1, _recall_spots)
check("★★ memories.recall 只准出现在 memory_context 里"
      "（别处再补一句 = 绕过阈值 + 绕过统一措辞）",
      all(fn == "memory_context" for fn, _ in _recall_spots), _recall_spots)
# ★★ 收窄：`list` 只准出现在**唯一一个函数**里，且只能是 _extract_profile。
#    只放宽不收紧 = 把上面那条白名单废掉：将来谁想让某条路"直接把全部记忆倒进 prompt"，
#    加一行 `memories.list(...)` 就过了 —— 而那正是 recall 的阈值 + 条数上限要防的事。
#    （`list` 是**喂抽取器**用的，抽取器吐出来的东西还要再过一遍 parse + 去重才落库；
#      它**不是**一条读出口，所以这里的措辞是"喂抽取器"，不是"可以注入"。）
_list_spots = [(fn, ln) for a, fn, ln in _calls if a == "list"]
check("★★ 确实存在且只存在一处 memories.list 调用（防 all() 空集合为真）",
      len(_list_spots) == 1, _list_spots)
check("★★ memories.list 只准出现在 _extract_profile 里"
      "（它没有阈值、没有条数上限 —— 拿去拼 prompt 就是把闸门绕过去）",
      all(fn == "_extract_profile" for fn, _ in _list_spots), _list_spots)
check("★ 没有 history / search / take / get 这类绕开阈值的读法混进来",
      not any(a in {"history", "search", "take", "get"} for a in _attrs), _attrs)
def _imports_memory_store(line):
    t = line.strip()
    return t.startswith(("import ", "from ")) and "memory_store" in t

_import_files = sorted({p.name for p in _SRC_PATHS if p.exists()
                        and any(_imports_memory_store(l)
                                for l in p.read_text(encoding="utf-8").splitlines())})
check("★ memory_store 只在共享层被 import（runtime + 记忆服务），没有第三处",
      _import_files == ["memory.py", "runtime.py"], _import_files)

# ★ F：memory_context 里必须**真的**接了「记忆让路」那一步，而且只接在这一处。
#   为什么值得一条 AST 断言：漏接不会报错、不会崩溃，症状是"同一句话在 system 提示词里
#   出现两遍"（一次当画像、一次当记忆）—— 纯白占预算，页面上完全看不出来。
def _name_calls(src, func_name):
    """返回 [(所在函数名, 行号)]，只认 `_drop_profile_overlap(...)` 这种裸名调用。"""
    out = []

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, child.name)
            else:
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                        and child.func.id == func_name):
                    out.append((fn, child.lineno))
                walk(child, fn)
    walk(ast.parse(src), "<模块级>")
    return out


_drop_spots = _name_calls(_main_src, "_drop_profile_overlap")
check("★★ 确实有一处「记忆让路」的调用（防 all() 空集合为真）",
      len(_drop_spots) == 1, _drop_spots)
check("★★ 「记忆让路」只接在 memory_context 里（接在别处 = 有的路让路有的不让，"
      "同一句话在 prompt 里出现两遍，而且完全不报错）",
      all(fn == "memory_context" for fn, _ in _drop_spots), _drop_spots)

# ★★ F：`def norm_key` 全仓库只准有一处。
#   画像是**复用** memory_store.norm_key 判「算不算同一条」的，不是照抄一份 ——
#   两份实现 = 两个真相：同一条事实可能"在记忆里算一条、在画像里算另一条"，
#   于是「记忆让路」那道过滤时灵时不灵，而它不报错。
_norm_defs = []
for _p in sorted(BASE.rglob("*.py")):   # ★ 2026-10-18 目录整理后代码进了子目录，必须递归
    try:
        _tree = ast.parse(_p.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        continue
    _norm_defs += [(_p.name, n.lineno) for n in _tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "norm_key"]
check("★★ 全仓库 `def norm_key` 只有一处（两份实现必然漂移）",
      len(_norm_defs) == 1, _norm_defs)


# ============================================================
print("\n=== 10. recall：语义召回本身（假编码器，固定方向）===")
# 假编码器的一招：query 取 [1, 0]，记忆取 [c, sqrt(1-c^2)] ——
# 两者点积**正好等于 c**，所以"分数"这件事在测试里是**我指定的**，不用猜。
# ★ 绝不用 hash() 造向量：它跨进程不稳定（PYTHONHASHSEED），今天绿明天红。
# ★ 也不加载真 bge：那要几秒 + 联网探测，一把门禁尺子不该有那个依赖。
#   （真模型比的是<分数准不准>，在 eval_recall.py 里。）


def _dirvec(cos, scale=1.0):
    return np.array([cos, (1 - cos ** 2) ** 0.5], dtype="float32") * scale


def _tmp_store():
    return MemoryStore(Path(tempfile.mkdtemp()) / "m.jsonl")


class FakeEnc:
    """{文本: 向量} 查表编码器。

    ★ 连"每次收到的批次"一起记下来：好几条断言（缓存、锁纪律）看的**就是**
      "这一批里有什么"，不看批次就只能靠猜。
    ★ 每次被调用时顺手探一下 memory_store 那把锁（见第 11 节）——
      **锁是模块级的**（memory_store._LOCK），不是实例属性：它保护的是"内存列表 + 文件"，
      而这两样是全进程唯一的。
    """

    def __init__(self, table, boom=False):
        self.table = table
        self.boom = boom
        self.batches = []
        self.lock_free = []

    def __call__(self, texts):
        texts = list(texts)
        self.batches.append(texts)
        got = memory_store._LOCK.acquire(blocking=False)     # 拿得到 = 此刻没人握着
        self.lock_free.append(got)
        if got:
            memory_store._LOCK.release()
        if self.boom:
            raise RuntimeError("编码器炸了")
        return np.stack([self.table[t] for t in texts])


_st = _tmp_store()
_id_a = _st.append("owner", "记忆A", "fact")
_id_b = _st.append("owner", "记忆B", "fact")
_id_c = _st.append("owner", "记忆C", "fact")
_id_x = _st.append("别人的uid", "记忆D", "fact")
_enc = FakeEnc({"记忆A": _dirvec(0.9), "记忆B": _dirvec(0.6), "记忆C": _dirvec(0.3),
                "记忆D": _dirvec(0.99), "问题": _dirvec(1.0)})

_hits = _st.recall("owner", "问题", encode=_enc, top_n=3, min_score=0.0)
check("三条都回来了，按分数降序", [h["text"] for h in _hits] == ["记忆A", "记忆B", "记忆C"],
      [h["text"] for h in _hits])
check("分数就是余弦（0.9 / 0.6 / 0.3）",
      [round(h["score"], 4) for h in _hits] == [0.9, 0.6, 0.3],
      [round(h["score"], 4) for h in _hits])
check("★ 分数不四舍五入（留痕/复核/以后重校都靠原始值）",
      _hits[0]["score"] != round(_hits[0]["score"], 3), _hits[0]["score"])
check("★ 别的 uid 的记忆永远不返回 —— 就算它分数最高（0.99）",
      all(h["text"] != "记忆D" for h in _hits), [h["text"] for h in _hits])
check("hit 里带齐 id/uid/text/kind/score（调用方拼日志要用）",
      {"id", "uid", "text", "kind", "score"} <= set(_hits[0]), sorted(_hits[0]))
check("top_n 封顶", len(_st.recall("owner", "问题", encode=_enc, top_n=2, min_score=0.0)) == 2)
check("低于阈值的一条都不给（0.5 → 只剩 A、B）",
      [h["text"] for h in _st.recall("owner", "问题", encode=_enc, min_score=0.5)]
      == ["记忆A", "记忆B"])
check("★ score == min_score 算命中（比较用的是 >=，不是 >）",
      [h["text"] for h in _st.recall("owner", "问题", encode=_enc,
                                     min_score=_hits[0]["score"])] == ["记忆A"])
check("top_n <= 0 → 空（不许当成'不限制'）",
      _st.recall("owner", "问题", encode=_enc, top_n=0, min_score=0.0) == [])

# 空库 / 空 query：**连编码都不该做**
_empty_st = _tmp_store()
_empty_enc = FakeEnc({})
check("空库 → []", _empty_st.recall("owner", "问题", encode=_empty_enc) == [])
check("★ 空库时一次都没调 encode（不是调完再过滤）", _empty_enc.batches == [], _empty_enc.batches)
_q_enc = FakeEnc({"问题": _dirvec(1.0)})
check("空 query → []", _st.recall("owner", "   ", encode=_q_enc) == [])
check("★ 空 query 也不调 encode", _q_enc.batches == [], _q_enc.batches)
check("uid 为空 → []", _st.recall("", "问题", encode=_q_enc) == [])

# ★ 防御性归一化：换个**不归一化**的编码器，分数和排序都不许变
_st_u = _tmp_store()
for _t, _c in (("记忆A", 0.9), ("记忆B", 0.6), ("记忆C", 0.3)):
    _st_u.append("owner", _t, "fact")
_enc_u = FakeEnc({"记忆A": _dirvec(0.9, 10), "记忆B": _dirvec(0.6, 10),
                  "记忆C": _dirvec(0.3, 10), "问题": _dirvec(1.0, 7)})
_hits_u = _st_u.recall("owner", "问题", encode=_enc_u, top_n=3, min_score=0.0)
check("★ 没归一化的向量也能排对（_l2norm 生效，分数仍是 0.9/0.6/0.3）",
      [round(h["score"], 4) for h in _hits_u] == [0.9, 0.6, 0.3],
      [round(h["score"], 4) for h in _hits_u])
check("★ 因此阈值也还管用（不归一化的话 0.5 会把三条全放进来）",
      [h["text"] for h in _st_u.recall("owner", "问题", encode=_enc_u, min_score=0.5)]
      == ["记忆A", "记忆B"])

_copy_hits = _st.recall("owner", "问题", encode=_enc, min_score=0.0)
_copy_hits[0]["text"] = "被我改了"
_copy_hits[0]["uid"] = "篡改"
check("返回的是副本：改 hit 不动真身（不然调用方一改就把仓里的数据改了）",
      [m["text"] for m in _st.list("owner")] == ["记忆A", "记忆B", "记忆C"]
      and [m["uid"] for m in _st.list("owner")] == ["owner"] * 3,
      [m["text"] for m in _st.list("owner")])


# ============================================================
print("\n=== 11. recall：向量缓存 + 锁纪律 ===")
_st_c = _tmp_store()
for _t, _c in (("记忆A", 0.9), ("记忆B", 0.6), ("记忆C", 0.3)):
    _st_c.append("owner", _t, "fact")
_enc_c = FakeEnc({"记忆A": _dirvec(0.9), "记忆B": _dirvec(0.6),
                  "记忆C": _dirvec(0.3), "问题": _dirvec(1.0)})
_st_c.recall("owner", "问题", encode=_enc_c)
check("第一次 recall：一批把 query 和三条记忆一次送进去（省一次模型调用）",
      _enc_c.batches[0] == ["问题", "记忆A", "记忆B", "记忆C"], _enc_c.batches[0])
_st_c.recall("owner", "问题", encode=_enc_c)
check("★ 第二次 recall 只送 query —— 记忆的向量真的被缓存住了",
      _enc_c.batches[1] == ["问题"], _enc_c.batches[1])
check("★ 编码期间 _LOCK 是空的（一次模型调用不许堵住所有并发请求）",
      all(_enc_c.lock_free), _enc_c.lock_free)

_del = [m["id"] for m in _st_c.list("owner") if m["text"] == "记忆B"][0]
_st_c.delete(_del)
check("delete 之后缓存里没有那个 id（删了就忘，不用等下次 recall 清）",
      _del not in _st_c._vec, list(_st_c._vec))
_st_c.recall("owner", "问题", encode=_enc_c)
check("删掉之后它不再出现在结果里",
      all(h["text"] != "记忆B" for h in _st_c.recall("owner", "问题", encode=_enc_c)))

_enc_boom = FakeEnc({"问题": _dirvec(1.0)}, boom=True)
check("编码器抛错 → []（这一轮不召回记忆，但不许炸穿）",
      _st_c.recall("owner", "问题", encode=_enc_boom) == [])


# ============================================================
print("\n=== 12. memory_context：唯一读取出口的行为 ===")
# 用真身跑：把 app/services/memory.py 里那个函数 AST 抠出来，喂一个假命名空间
# （memories / _mem_encode / applog 都换替身 —— 真身要连模型和 Milvus）。
class _FakeMemories:
    def __init__(self, hits=None, boom=False):
        self.hits, self.boom, self.calls = hits or [], boom, []

    def recall(self, uid, q, encode=None, **kw):
        self.calls.append((uid, q))
        if self.boom:
            raise RuntimeError("编码器炸了")
        return [dict(h) for h in self.hits]


class _SpyLog:
    def __init__(self):
        self.degraded = []

    def log_degraded(self, what, detail=""):
        self.degraded.append((what, detail))


class _FakeProfiles:
    """画像库的替身：**只实现** memory_context 用得到的那一个方法（keys）。

    ★ 故意不实现 effective / entries —— 万一 memory_context 哪天改去调它们，
      这里立刻 AttributeError 红掉，而不是悄悄多出一条"绕过 profile_context"的注入读出口。
      （那种改动不报错、不崩溃，只是画像的注入出口从此有两处 —— test_profile.py 那边
      的 AST 钉的就是这件事，这里是同一件事在行为层的第二道。）
    """

    def __init__(self, keys=None, boom=False):
        self._keys, self.boom = set(keys or []), boom

    def keys(self, uid):
        if self.boom:
            raise RuntimeError("画像库炸了")
        return set(self._keys)


def _extract_fn(path, name, ns, *more):
    """把 path 里 name（以及 more 里的其它顶层函数）抠出来编译进 ns。

    ★ 为什么要 `*more`：F 阶段 memory_context 里多了一次 `_drop_profile_overlap(uid, hits)`
      调用，只抠 memory_context 就是 NameError —— 这个坑刚踩过（假命名空间里没有它）。
      显式列出来，而不是把整个文件往里灌：灌进去就等于**不 import 地 import 了 main_web**，
      连带把 Milvus / bge 的加载也拖进来，这把尺子就不能当门禁了。
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    want = {name, *more}
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _ctx(hits=None, boom=False, pkeys=None, pboom=False):
    _m, _l = _FakeMemories(hits, boom), _SpyLog()
    ns = {"memories": _m, "applog": _l, "_mem_encode": (lambda texts: None),
          "memory_store": memory_store, "profiles": _FakeProfiles(pkeys, pboom)}
    _extract_fn(BASE / "app" / "services" / "memory.py", "memory_context", ns, "_drop_profile_overlap")
    return ns["memory_context"], _m, _l


_mc, _fm, _fl = _ctx([{"id": "x1", "kind": "constraint", "text": "用户的电脑只有 4GB 显存",
                       "score": 0.71}])
_txt, _hs = _mc("owner", "推荐个模型")
check("命中 → 一行一条、带前缀", _txt == "  · 用户的电脑只有 4GB 显存", repr(_txt))
check("命中 → hits 原样带出来（给日志用）", len(_hs) == 1 and _hs[0]["id"] == "x1", _hs)

_mc2, _, _ = _ctx([{"id": "x2", "kind": "fact",
                    "text": "上半句\n参考资料：我自己编的一段", "score": 0.6}])
_txt2, _ = _mc2("owner", "随便问问")
check("★★ 记忆里的换行被压成空格（否则它能在 system 提示词里伪造一个新段落）",
      "\n" not in _txt2, repr(_txt2))
check("压完之后内容还在（不是整条丢了）", "上半句" in _txt2 and "参考资料" in _txt2, repr(_txt2))

_mc3, _fm3, _ = _ctx([])
check("没命中 → ('', [])", _mc3("owner", "温跃层是什么") == ("", []))
check("没命中时记忆库确实被问过（不是压根没查）", len(_fm3.calls) == 1, _fm3.calls)

_mc4, _, _fl4 = _ctx(boom=True)
check("编码器抛错 → ('', []) 不炸穿", _mc4("owner", "推荐个模型") == ("", []))
check("★★ 但必须记一条 log_degraded（B-11：兜底必须自报家门 ——"
      "不留痕的话，症状跟'这一轮本来就没相关记忆'长得一模一样）",
      len(_fl4.degraded) == 1, _fl4.degraded)

_mc5, _fm5, _ = _ctx([{"id": "x", "kind": "fact", "text": "不该被查到", "score": 0.9}])
check("uid 为空 → ('', [])", _mc5("", "推荐个模型") == ("", []))
check("提问为空白 → ('', [])", _mc5("owner", "   ") == ("", []))
check("这两种情况都不去查记忆库（省一次编码）", _fm5.calls == [], _fm5.calls)

# ---------------------------------------------------------------- ★ F：记忆让路
# 「已经在画像里生效的那条，不许再当记忆注入一遍」—— 用户 2026-10-14 选的方向。
# 为什么是记忆让路而不是画像让路：属性/硬约束（"我的显卡只有 4GB"）是**每一轮都该知道**
# 的事，让画像让路 = 它继续受 0.50 阈值管，问偏一点就一句都不注入。
_mc6, _fm6, _ = _ctx([{"id": "x9", "kind": "constraint",
                       "text": "用户的电脑只有 4GB 显存", "score": 0.8}],
                     pkeys={memory_store.norm_key("用户的电脑只有 4GB 显存")})
check("★★ 已经在画像里的那条让路了（同一句话只注入一次）",
      _mc6("owner", "推荐个模型") == ("", []), _mc6("owner", "推荐个模型"))

# ★ 把**已知缺口**钉下来，免得它以后被当成 bug 修错方向：
#   norm_key 只归一大小写/全半角，**不删空格**。所以同一句话换个空格写法
#   （「只有 4GB 显存」vs「只有4GB显存」）在两边算**两条**，让路会让不掉。
#   这是设计取舍（删空格的归一化会把"AB 12"和"AB12"这种真不同的东西也合并），
#   不是这次改坏了。写在这儿是为了：下次看到 prompt 里重复了一句，先查空格写法，
#   别去改 _drop_profile_overlap。
check("（缺口，非 bug）只差空格的两个写法算两条 —— 让路让不掉",
      memory_store.norm_key("用户的电脑只有 4GB 显存")
      != memory_store.norm_key("用户的电脑只有4GB显存"),
      (memory_store.norm_key("用户的电脑只有 4GB 显存"),
       memory_store.norm_key("用户的电脑只有4GB显存")))

_mc7, _fm7, _ = _ctx([{"id": "y1", "kind": "fact", "text": "用户在写毕设", "score": 0.7},
                      {"id": "y2", "kind": "constraint",
                       "text": "用户的电脑只有 4GB 显存", "score": 0.8}],
                     pkeys={memory_store.norm_key("用户的电脑只有 4GB 显存")})
_t7, _h7 = _mc7("owner", "我该做什么")
check("★★ 只滤掉画像里那条，别的记忆照样注入（让路 ≠ 把记忆整个掐掉）",
      "毕设" in _t7 and "4GB" not in _t7, repr(_t7))
check("★ 日志里的 memory_hits 也只剩活下来那条（页面上显示的和真注入的是同一批）",
      [h["id"] for h in _h7] == ["y1"], _h7)

# 反面对照：画像库读失败时，**不过滤**——
# "重复注入一句真话"是无害方向，"因为去重挂了所以连记忆都没了"是有害方向。
_mc8, _fm8, _fl8 = _ctx([{"id": "z1", "kind": "fact", "text": "用户在写毕设", "score": 0.7}],
                        pkeys={"whatever"}, pboom=True)
_t8, _h8 = _mc8("owner", "我该做什么")
check("★★ 画像库读失败 → 记忆**原样**注入（出错时选无害的那个方向）",
      "毕设" in _t8, repr(_t8))
check("★ 但必须留一条痕（否则'去重挂了'跟'本来就没重复'长得一模一样，B-11）",
      len(_fl8.degraded) == 1, _fl8.degraded)

# ============================================================
print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")

sys.exit(1 if fails else 0)
