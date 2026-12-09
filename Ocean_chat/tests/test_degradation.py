# -*- coding: utf-8 -*-
"""
失败兜底回归网 —— C3 的尺子。改完 main_web / 两个引擎 / applog 之后跑一下。

    ../venv/Scripts/python.exe test_degradation.py

★ 跟 test_agent_plumbing.py 分工（两个都要跑，测的不是一回事）：
    test_agent_plumbing.py 问的是「**接线**对不对」—— 功能有没有接上；
    本文件问的是「**坏了会怎么样**」—— 失败可不可见、降级会不会伪装成正常。
★ 跟 eval_generation.py 的区别：
    那边的尺子是 **LLM 裁判**，会抖（`temperature=0` 也不完全确定，同一批答案
    跑两次 nomerge 能差 0.6pp）。本文件的断言**全是二值的** —— 不需要模型、
    不需要网络、不需要 Milvus 锁，几秒出结果。
    项目里过去四次「尺子自己坏掉」全出在「用模型判模型」上，这一套专门补那个缺口。

做法沿用 test_agent_plumbing.py：用 ast 把文件里**真实的函数**抠出来，塞进一个
只有假依赖的命名空间里跑 —— 不 import main_web（它 import 那一下就连 Milvus，
而 Milvus-Lite 是单进程独占锁，跟开着的网页打架）。

退出码：0 = 全过，1 = 有失败（可以当门禁用。test_agent_plumbing.py 不返回非零，
那是它的历史遗留，别学）。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import ast
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
WEB = BASE / "main_web.py"
SRC = [BASE / "app" / "config.py", BASE / "app", WEB]   # config 最前：常量先就位   # ★ app/ 在前：常量先就位
ENGINE_LOCAL = BASE / "engines" / "Ocean_RAG.py"
ENGINE_ONLINE = BASE / "engines" / "Ocean_RAG_online.py"
ORACLE = BASE / "ingest" / "OREantest.py"

fails = []


def _safe(text) -> str:
    """打印前压成 GBK 能显示的样子。中文 Windows 控制台是 GBK，
    断言失败时 extra 里可能带模型输出的 emoji，直接 print 会抛
    UnicodeEncodeError —— 把「测试失败」变成「测试崩了」。"""
    return str(text).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


def call_endpoint(fn, *args, **kwargs):
    """调 chat_endpoint —— 它现在还是 `async def`（C3 步骤 4 要改成 `def`）。
    两种情况都得跑得动，否则这把尺子只能在修完之后用，那就没有"看着它红"了。"""
    import asyncio
    res = fn(*args, **kwargs)
    if asyncio.iscoroutine(res):
        return asyncio.run(res)
    return res


def spy_applog(sink):
    """造一个假的 applog 模块，把调用记进 sink。

    为什么需要它：生产代码里调的是 `applog.log_degraded(...)`（模块属性），
    不是裸的 `log_degraded(...)`。命名空间里塞一个同名函数是**没用的** ——
    那样 NameError 会在跑的时候才炸，而"这个假依赖压根没接上"这种错
    正好会让测试变成假绿（函数体根本没执行到那一行）。
    所以统一走这个 helper，形状跟真 applog 的公开接口对齐。

    另外记下的是 **调用参数原文**，不做任何加工 —— 断言该看"它到底说了什么"，
    而不是"它有没有被调用过"。
    """
    def _rec(level):
        return staticmethod(lambda *a, **k: sink.append((level,) + a))
    return type("SpyAppLog", (), {
        "log_degraded": _rec("degraded"),
        "log_exception": _rec("exception"),
        "log_event": _rec("event"),
        "configure": staticmethod(lambda path=None: path),
    })


class _FakeUploadStore:
    """测试替身：端点只需要 render()；其余方法给 /upload 那三条路由用。"""
    @staticmethod
    def render(uid, sid): return ""
    @staticmethod
    def list_cards(uid, sid): return []
    @staticmethod
    def add(*a, **k): return None
    @staticmethod
    def remove(*a, **k): return False
    @staticmethod
    def brief(*a, **k): return ""


def _iter_src(path):
    """path 归一成文件列表。允许传 [文件或目录] —— 2026-12 重构后函数/常量分居
    main_web.py 和 app/，这样搬代码时测试不用跟着改路径。"""
    if isinstance(path, (list, tuple)):
        out = []
        for p in path:
            p = Path(p)
            if p.is_dir():
                out.extend(sorted(p.rglob("*.py")))
            elif p.exists():
                out.append(p)
        return out
    return [Path(path)]


def extract(path, want, ns):
    """把 path 里指定的顶层函数/赋值抠出来，编译进 ns。装饰器一律剥掉
    （@app.post 是 FastAPI 的东西，这里不需要，留着会在 exec 报错）。
    ★ 支持跨多个文件找（见 _iter_src），同名取第一次遇到的。"""
    # ★ 先常量、后函数（跨文件找之后，默认参数可能在 def 时还不存在）
    assigns, funcs, found = [], [], set()
    for f in _iter_src(path):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want:
                if n.name in found:
                    continue
                n.decorator_list = []
                funcs.append(n)
                found.add(n.name)
            elif isinstance(n, ast.Assign):
                names = {t.id for t in n.targets if isinstance(t, ast.Name)}
                hit = names & want
                if hit and not (hit <= found):
                    assigns.append(n)
                    found |= hit
    exec(compile(ast.Module(body=assigns + funcs, type_ignores=[]), "<extract>", "exec"), ns)
    return ns


# ============================================================================
print("\n=== 0. 日志器自己不能是最脆弱的一环 ===")
# 这是 C3 的第一原则：兜底代码自己要挂，比不兜底还糟。
# main_web.py:389 那条注释已经写过一次（"这行别放 emoji —— 兜底日志自己把请求
# 搞挂，比不兜底还糟"），现在把它变成机器能查的断言。

try:
    from core import applog
    HAS_APPLOG = True
except ImportError as e:
    applog = None
    HAS_APPLOG = False
    check("applog 模块存在", False, f"还没写：{e!r}")

if HAS_APPLOG:
    tmpdir = Path(tempfile.mkdtemp())
    applog.configure(tmpdir / "app.log")

    # ① 正常写：中文 + emoji 都得活着落盘
    try:
        applog.log_degraded("测试降级 🌊", "详情 emoji ✅")
        wrote_ok, write_err = True, ""
    except Exception as e:
        wrote_ok, write_err = False, repr(e)
    check("写日志不抛异常", wrote_ok, write_err)

    body = (tmpdir / "app.log").read_text(encoding="utf-8") if (tmpdir / "app.log").exists() else ""
    check("中文落盘没变成 \\uXXXX 转义", "测试降级" in body, body[-200:])
    check("emoji 落盘没被吃掉", "🌊" in body, body[-200:])

    # ② 目标目录不可写 —— 日志器必须自己咽下去，绝不把业务拖下水
    applog.configure(Path("Z:/这个盘不存在/app.log"))
    try:
        applog.log_degraded("写不进去也要活着")
        unlinkable_ok = True
    except Exception as e:
        unlinkable_ok = False
        unlinkable_ok = repr(e)
    check("目录不可写时，写日志仍然不抛", unlinkable_ok is True, unlinkable_ok)

    # ③ 一句日志里塞进打不出来的字符（代理对/私用区）也不能抛
    try:
        applog.log_degraded("乱码测试", "\ud800 半个代理对")
        weird_ok = True
    except Exception as e:
        weird_ok, weird_err = False, repr(e)
    check("日志里有不可编码字符也不抛", weird_ok, "" if weird_ok else weird_err)


# ============================================================================
print("\n=== 1. import 期会跑的 print，字面量必须是 GBK 能打出来的 ===")
# main_web.py:29/32 那两行 print 带着 🌐 / 🖥️，从 PowerShell（GBK 控制台）启动时
# 会在 import 阶段抛 UnicodeEncodeError —— **服务根本起不来**。
# 文件自己在 40-41 行认领了这个 bug，但没人防住它。
#
# ⚠️ 为什么不直接 `python -c "import main_web"` 实测：那会连 Milvus、加载 bge，
#    几十秒起步，而且跟开着的网页抢锁。**静态查字面量**又快又准，还不用独占库
#    —— "这条 print 在 GBK 控制台上会不会炸"完全由字面量决定，跟运行时无关。


def _module_level_prints(path):
    """列出【模块顶层、import 期就会执行到】的 print 里的字符串字面量。"""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = []

    def walk(node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "print":
                for a in sub.args:
                    for lit in ast.walk(a):
                        if isinstance(lit, ast.Constant) and isinstance(lit.value, str):
                            found.append((lit.lineno, lit.value))

    def is_main_guard(node):
        """`if __name__ == "__main__":` 里的东西 **import 时不会跑**。
        ⚠️ 第一版漏了这个判断，把两个引擎命令行 demo 里的 emoji 全报成了
           "启动会崩" —— 五个假警报。这正是「尺子自己会有 bug」那条规律的现场版。"""
        t = node.test
        if not isinstance(t, ast.Compare) or len(t.comparators) != 1:
            return False
        return (isinstance(t.left, ast.Name) and t.left.id == "__name__"
                and isinstance(t.comparators[0], ast.Constant)
                and t.comparators[0].value == "__main__")

    def scan(body):
        for node in body:
            if isinstance(node, ast.FunctionDef):
                continue                      # 函数体不在此刻执行
            if isinstance(node, ast.If):
                if is_main_guard(node):
                    continue                  # 命令行入口，import 时不跑
                # ENGINE 那两行 print 就在 if/else 里 —— 但只走其中一支
                scan(node.body)
                scan(node.orelse)
            elif isinstance(node, (ast.ClassDef,)):
                continue
            else:
                walk(node)

    scan(tree.body)
    return found


bad_prints = []
for lineno, s in _module_level_prints(WEB):
    try:
        s.encode("gbk")
    except UnicodeEncodeError:
        bad_prints.append((lineno, s))
check("main_web 的启动期 print 全部 GBK 安全", not bad_prints,
      "会崩在 import 阶段：" + "; ".join(f"L{n} {t[:30]!r}" for n, t in bad_prints))

# 两个引擎同罪同罚（它们也被 import 进 main_web）
for p in (ENGINE_LOCAL, ENGINE_ONLINE):
    bad = []
    for lineno, s in _module_level_prints(p):
        try:
            s.encode("gbk")
        except UnicodeEncodeError:
            bad.append((lineno, s))
    check(f"{p.name} 的启动期 print 全部 GBK 安全", not bad,
          "; ".join(f"L{n} {t[:30]!r}" for n, t in bad))


# ── 1b. 再往里扫一层：main_web 在 import 期**调用**的函数体内的 print ──
# ⚠️ 这一节是被真事故逼出来的。上面那套只扫"模块顶层的语句"，它报全绿；
#    可 `python -c "import main_web"`（GBK 控制台）当场就崩了 ——
#    炸的是 OREantest.init_milvus_lite() 里那句 `print("[Milvus-Lite] ✅集合…")`，
#    而 init_milvus_lite() 正是 **main_web 在模块顶层直接调用的**。
#    函数体在"看源码顶部"的视角里是隐形的，可它此刻真的在跑。
#    ⇒ 尺子的盲区就这么来的：**判据只看了一层，而执行是往下走的。**
#    这也解释了另一件事：为什么静态扫描不能替代真跑一次 —— 两个都要有。
_FILES = (WEB, ORACLE, ENGINE_LOCAL, ENGINE_ONLINE)
_FUNCS = {}          # 函数名 → (文件, 函数节点)
for _p in _FILES:
    for _n in ast.parse(Path(_p).read_text(encoding="utf-8")).body:
        if isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _FUNCS.setdefault(_n.name, (_p, _n))

# 起点：main_web 模块顶层直接调用的裸名字函数（init_milvus_lite / load_embedding …）
_todo, _seen_names, _startup_prints = [], set(), []
for _n in ast.parse(WEB.read_text(encoding="utf-8")).body:
    if isinstance(_n, ast.If):
        continue                      # 顶层 if 里的调用同上，先不追（下面的 BFS 会兜到）
    for _sub in ast.walk(_n):
        if isinstance(_sub, ast.Call) and isinstance(_sub.func, ast.Name):
            _todo.append(_sub.func.id)

# 顺着调用链走（带 visited 防环；两个引擎互相 import，环是真实存在的）
_visited = set()
while _todo:
    _name = _todo.pop()
    if _name in _visited or _name not in _FUNCS:
        continue
    _visited.add(_name)
    _p, _fn = _FUNCS[_name]
    for _sub in ast.walk(_fn):
        if isinstance(_sub, ast.Call) and isinstance(_sub.func, ast.Name):
            if _sub.func.id == "print":
                for _a in _sub.args:
                    for _lit in ast.walk(_a):
                        if isinstance(_lit, ast.Constant) and isinstance(_lit.value, str):
                            _startup_prints.append((_p.name, _lit.lineno, _lit.value))
            else:
                _todo.append(_sub.func.id)

_bad_deep = []
for _fname, _ln, _s in _startup_prints:
    try:
        _s.encode("gbk")
    except UnicodeEncodeError:
        _bad_deep.append((_fname, _ln, _s))
check(f"顺着 main_web 的启动调用链往里扫（{len(_visited)} 个函数），print 也全部 GBK 安全",
      not _bad_deep,
      "; ".join(f"{f}:{n} {t[:30]!r}" for f, n, t in _bad_deep))


# ============================================================================
print("\n=== 2. 降级必须留痕：rerank 回退到 RRF 时要说出来 ===")
# hit@1 会从 96% 掉到 76%，但用户和日志**都看不出来** —— 这是"降级伪装成正常"的典型。
# 正面榜样是同文件里的 by_fallback：路由兜底会自报家门。

hits_records = []
fake_client = object()

fake_hits = [
    {"id": 757 + i, "title": "温跃层是什么", "text": f"第{i}块正文", "score": 9.0 - i}
    for i in range(4)
]


def boom_rerank(client, collection, query_emb, query_text, top_k=8, **kw):
    raise RuntimeError("假装显存不足")


def spy_rrf(client, collection, query_emb, top_k=8, **kw):
    return fake_hits[:top_k]


def spy_build(hits, top_n=8, budget=0):
    # 形状照抄 context_builder.build_context 的真实返回：{"groups":[...], "context": str}
    # 每条 group 要有 title / score / n_merged / ids / text（rag_pipeline 逐个取用）。
    return {"groups": [{"title": h["title"], "score": h["score"], "n_merged": 1,
                        "ids": [h["id"]], "text": h["text"]} for h in hits[:top_n]],
            "context": "资料正文"}


def _const_from(path, name):
    """从某个 .py 里静态读出顶层常量的值。

    ★ 不 import OREantest：那会拉起 torch + sentence_transformers，几十秒起步，
    而这套测试的立身之本就是"静态查，不连库不加载模型"。
    ★ 不手抄数字：手抄的话哪天改了上线值，这里拿着旧值继续跑，测试照样全绿 ——
    "尺子自己悄悄失效"本项目踩过一次，不踩第二次。
    """
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and any(
                getattr(t, "id", "") == name for t in n.targets):
            return n.value.value
    raise SystemExit(f"{path} 里找不到常量 {name} —— 测试没法继续")


rns = {"json": json, "time": __import__("time"), "print": print, "Path": Path,
       "client": fake_client, "collection_name": "c", "my_embedding": None,
       "RAG_CONTEXT_BUDGET": 12000,
       # 真实运行时来自 `from OREantest import *`；这里是把 rag_pipeline 抠出来跑，得自己补
       "BM25_POOL_PROD": _const_from(ORACLE, "BM25_POOL_PROD"),
       "get_batch_embedding": lambda qs, emb: [[0.0]],
       "recall_for": lambda n: 32,
       "rerank_search": boom_rerank,
       "rrf_search": spy_rrf,
       "build_context": spy_build,
       "applog": spy_applog(hits_records),
       }
extract(SRC, {"rag_pipeline"}, rns)
# rag_pipeline(user_query, top_k) —— client / my_embedding / collection_name 全走模块全局，
# 从上面的假命名空间里取（跟 test_agent_plumbing.py 第 15 节一个套路）。
# C3 之后它返回三元组 (chunks, context, 走的哪条路)。
_path = rns["rag_pipeline"]("温跃层", top_k=8)[2]

check("rerank 失败时返回的 retrieval_path 是 'rrf_fallback'",
      _path == "rrf_fallback", _path)

degraded_calls = [c for c in hits_records if c[0] == "degraded"]
check("rerank 失败时调了 log_degraded（降级自报家门）", bool(degraded_calls), hits_records)
if degraded_calls:
    _, what, detail = degraded_calls[0]
    check("降级记录里说清了是 rerank 降成 RRF",
          "rerank" in what.lower() and "rrf" in what.lower(), what)
    check("降级记录里带了原因", "显存" in str(detail) or "RuntimeError" in str(detail), detail)
    # 这是"降级不许伪装成正常"的核心：那条日志得说清**代价**，
    # 不然半年后看到"rerank 失败"四个字，根本不知道影响有多大。
    check("降级记录里写明了代价（hit@1 从 96% 掉到 76%）",
          "96%" in what and "76%" in what, what)


# ============================================================================
print("\n=== 3. 模型没吐合法 JSON 时要留痕（现在是一声不吭）===")
# parse_model_json_output 解析失败返回 None、零日志。调用方（route_tool）靠它触发
# 关键词兜底 —— 兜底是对的，但"兜底发生了"这件事必须留下痕迹。

logged = []
pns = {"json": json, "re": __import__("re"), "print": print,
       "Optional": __import__("typing").Optional, "Dict": __import__("typing").Dict,
       "applog": spy_applog(logged)}
extract(ENGINE_ONLINE, {"parse_model_json_output"}, pns)

got = pns["parse_model_json_output"]("这不是 JSON，模型今天不听话")
check("解析不了还是返回 None（兜底继续，不能改成抛）", got is None, got)
check("解析失败留下了一条日志", bool(logged), logged)
if logged:
    check("日志里带了模型的原始输出（不然没法判断是不是提示词的锅）",
          "这不是 JSON" in str(logged[0]), logged[0])

# 合法 JSON 不该刷日志（否则日志会被正常流量淹掉）
logged.clear()
ok = pns["parse_model_json_output"]('前置废话 {"answer":"好的","tool_call":""} 后置废话')
check("合法 JSON 仍然正常解析出来", isinstance(ok, dict) and ok.get("answer") == "好的", ok)
check("正常解析不产生降级日志", not logged, logged)

# ② 语法坏掉的 JSON 是**另一条**失败路径（正则抓到了、json.loads 挂了）。
# 第一版测试只喂了"压根没有大括号"那种，于是"唯一入口只留了一处痕"也能全绿 ——
# 尺子必须把两条路都踩到，否则"解析失败要留痕"这句话只兑现了一半。
logged.clear()
bad = pns["parse_model_json_output"]('{"answer": "缺个引号} 后面还有话')
check("JSON 语法错时也返回 None", bad is None, bad)
check("JSON 语法错时也留了痕（另一条路径，别只堵一个口）", bool(logged), logged)


# ============================================================================
print("\n=== 4. 出错时不留半截状态（decision 现在会泄漏到错误页上）===")
# 现状：路由成功、执行工具时炸了 → decision 还是那次成功的记录 →
# 页面同时渲染出「选了什么工具」的卡片和一个错误答案。日志里也一样。
# 这跟 C1 那轮 gold_blocks_kept 的 bug 是同一类：**指标/状态对失败不敏感**。

page = {}
records = []


class FakeTemplates:
    def TemplateResponse(self, request=None, name=None, context=None):
        page.update(context or {})
        return "HTML"


class FakeRequest:
    pass


class FakeSessions:
    def current_sid(self, uid):
        """端点要用它给 upload_store 定位会话（真身有这个口子）。"""
        return ""

    """会话替身 —— E1-b 之后端点改从服务端拿历史和分析了。

    这里全返回"没有历史、没有分析、记账成功"，也就是**E1 之前的老行为**：
    这一节测的是"出错时不留半截状态"，跟会话功能无关，别让它跟着变。
    ⚠️ _uid(FakeRequest()) 会是 ""（假 Request 上没有 .state）——
       _uid 里那层 getattr 就是为了让这种替身端点不崩。
    """

    def history(self, uid, sid=None):
        return []

    def list_sessions(self, uid, limit=50):
        return []

    def dialog(self, uid, sid=None):
        return []

    def take_analysis(self, uid):
        return ""

    def append_turn(self, uid, q, a, source_turn=None):
        return True

    def take_ask(self, uid, limit=1):
        """ask_user 的额度（B 档）。这里一律"还有额度" —— 本节量的是出错/并发，
        不受限量的影响；限量的边界在 test_agent_plumbing.py / test_session.py 里量。"""
        return True


ens = {"json": json, "re": __import__("re"), "time": __import__("time"), "Path": Path, "print": print,
       "Request": FakeRequest, "Form": lambda *a, **k: (a[0] if a else None),
       "templates": FakeTemplates(),
       "traceback": __import__("traceback"),
       "applog": spy_applog(records),
       "sessions": FakeSessions()}
# ★ 2026-10-12：chat_endpoint 渲染 index.html 改走 _page_context，抠函数是**白名单**式的，
#   漏了它测试会红在 NameError 上 —— 跟本节要测的"出错不留半截状态"毫无关系的那种红。
# ★ E3：chat_endpoint 现在会在派发**之前**调 memory_context 召回记忆，
#   白名单式抠函数漏了它 → NameError → 被兜底吞掉 → 这一节就变成了
#   "在测一个跟检索无关的 NameError"，而它自己毫无察觉（下面 run_tool_sync 同一回事）。
# ★ F：_profile_groups 也一起抠（_page_context 现在会调它，同上面那条理由）。
ens["upload_store"] = _FakeUploadStore
extract(SRC, {"_is_on", "_uid", "remember_turn", "chat_endpoint", "_page_context",
              "_profile_groups", "run_tool_sync",
              # ★ B 档：ask_user 的限量守卫（端点用 decision 之前过这一关）。
              #   少抠它 = NameError 秒回，而"秒回"正是这一节最怕的假绿（见第 5 节那段）。
              "_guard_ask", "TOOL_ASK", "TOOL_SEARCH", "TOOL_CHART", "ASK_USER_PER_SESSION",
              "_decision"}, ens)

# E2：这一节验的是"出错时不留半截状态"，跟记忆无关。
# 真 remember_turn 会起后台线程（不确定），这里换成只会点头的替身 ——
# 记忆本身由 test_memory.py 量。
ens["remember_turn"] = lambda *a, **k: None

ens.update({
    "trim_history": lambda h: h,
    "think_question": lambda q, h=None: "",
    "route_tool": lambda q, h=None, a="": {"tool": "search_knowledge",
                                           "args": {"query": "温跃层"},
                                           "args_json": "{}", "raw": "{}",
                                           "by_fallback": False},
    "run_tool": lambda t, a, q, h, an="", memories="", profile="", files="": (_ for _ in ()).throw(RuntimeError("检索炸了")),
    # E3：真 memory_context 要用 memories / my_embedding / applog，这个命名空间里没有
    #（别把真身塞进白名单，那会连带拖进编码器）。这里只关心"出错时的心态"，给个空手替身。
    "memory_context": lambda uid, q: ("", []),
    # ★ F：画像同款（空手替身 —— 本节不量画像，只要它别缺席）。
    #   "面板读不出来时页面照常"那条兜底在 test_profile.py 里单独量。
    "profile_context": lambda uid: ("", []),
    "profile_after_turn": lambda uid, source_turn: None,
    "profiles": type("_P", (), {"entries": lambda self, uid: []})(),
    "log_turn": lambda rec: records.append(rec),
})
call_endpoint(ens["chat_endpoint"], FakeRequest(), question="温跃层", deep_think="0")

check("错误显示在页面上（不是 500）", str(page.get("answer", "")).startswith("😵"), page.get("answer"))
check("出错时 decision 被重置（不留半截状态）", page.get("decision") is None, page.get("decision"))
check("出错时不渲染耗时（那几段没意义）", not page.get("timings"), page.get("timings"))

log_recs = [r for r in records if isinstance(r, dict)]
check("出错那一轮照样落盘", len(log_recs) == 1, records)
if log_recs:
    check("落盘里没有残留的工具决策", log_recs[0].get("tool") in (None, ""), log_recs[0].get("tool"))
    check("落盘里有堆栈（现在只有 repr(e)，堆栈全丢了）",
          "Traceback" in str(log_recs[0].get("traceback", "")), list(log_recs[0].keys()))
    check("正常轮次那条框也在（retrieval_path 字段本身存在）",
          "retrieval_path" in log_recs[0], list(log_recs[0].keys()))

# ⚠️ records 里同时装着两种东西：spy_applog 记的**元组**（"exception", what, exc）
# 和 log_turn 记的**字典**（落盘记录）。所以先滤类型再看下标 ——
# 直接 r[0] 会在 dict 上抛 KeyError: 0（这把尺子自己踩过一次）。
exc_recs = [r for r in records if isinstance(r, tuple) and r and r[0] == "exception"]
check("异常也进运维日志（不只是页面文本）", bool(exc_recs), records[:2])
if exc_recs:
    check("运维日志那条说明白是处理哪个问题时炸的",
          "温跃层" in str(exc_recs[0]), exc_recs[0])


# ============================================================================
print("\n=== 5. 一条慢请求不许冻住整个服务 ===")
# main_web.py:586 是 `async def chat_endpoint`，函数体却全是同步阻塞调用
# （route_tool / run_tool 里含 DeepSeek 的 requests.post，timeout=120）。
# 在事件循环上跑同步代码 = 这条请求期间**所有**请求都排队。
# 改法：去掉 async —— FastAPI 对同步路由会自动丢线程池。
#
# 这里真起一个 uvicorn，发两个并发请求量墙钟时间。不需要模型、不需要 Milvus：
# run_tool 换成 sleep，其余全是假的。

SLEEP = 2.5
# ⚠️ 第 5 节要把函数注册进**真的** FastAPI，所以这里必须用真的 Request / Form。
#    （第 4 节只是直接调用函数，用 FakeRequest + 假的 Form 就够了。）
#    两个坑都踩过：
#      · Request 用自定义类 → "Invalid args for response field"
#      · Form 用 `lambda *a: a[0]` 假造 → FastAPI 拿到一个普通字符串默认值，
#        把参数当成【查询参数】，于是表单 POST 全都 422（而且秒回，测试还以为通过了）
from fastapi import Request as _RealRequest, Form as _RealForm

# ★ G1：循环合并多步资料用的是 context_builder 里两个纯函数（整块裁 + 统一编号渲染）。
#   它只 import json，直接 import 最省事。
from core import context_builder as _cb

cns = {"json": json, "re": __import__("re"), "time": __import__("time"), "Path": Path, "print": print,
       "Request": _RealRequest, "Form": _RealForm,
       "templates": FakeTemplates(),
       "traceback": __import__("traceback"),
       "applog": spy_applog([]),
       # ★ G1：`AGENT_LOOP` 在生产里是个**表达式** `(ENGINE == "online")`，抠常量时它要
       #   一起在场，否则下面那句 extract 会以 "NameError: ENGINE" 的形式红 ——
       #   那跟本节要测的并发墙钟毫无关系。
       "ENGINE": "online"}
cns["upload_store"] = _FakeUploadStore
extract(SRC, {"TOOL_FILTER", "TOOL_UPLOAD", "_is_on", "_uid", "remember_turn", "chat_endpoint", "_page_context",
              "_profile_groups",
              # ★ B 档：同第 4 节，漏了就是秒回 —— 而秒回正是这一节要压住的假并行。
              "_guard_ask", "TOOL_ASK", "TOOL_SEARCH", "TOOL_CHART", "ASK_USER_PER_SESSION",
              "_decision",
              # ★ G1：/chat 也走循环本体了 —— 漏了 agent_loop 就是 NameError 秒回，
              #   而秒回恰恰是这一节要压住的假并行。
              "agent_loop", "_merge_observations", "_router_observation_block",
              "MAX_STEPS", "AGENT_LOOP", "GATHER_TOOLS",
              # ★ G2：循环现在按"取数/动作"两本账封顶 —— 少一个就是 NameError 秒回。
              "ACTION_TOOLS", "LOOP_TOOLS", "MAX_ACTION_STEPS", "_render_action_block",
              "TOOL_CALCULATE", "TOOL_CONVERT",
              "TOOL_BIGDATA_PROCESS", "TOOL_BIGDATA_STATUS", "TOOL_BIGDATA_RESULT",
              "BIGDATA_HINTS", "_fallback_route",
              "OBS_MAX_CHARS", "OBS_ITEM_CHARS", "TOOL_READ"}, cns)
cns["trim_by_blocks"] = _cb.trim_by_blocks
cns["render_context"] = _cb.render_context
cns["RAG_CONTEXT_BUDGET"] = 12000
# ★ E3：同上一节 —— 漏了 memory_context 就是 NameError 秒回，
#   那样墙钟时间会短得"看起来很并行"，把这一节真正要测的东西掩盖掉。
cns["memory_context"] = lambda uid, q: ("", [])
# ★ F：同款 —— 漏了画像这两处，端点就是 NameError 秒回 500，
#   而秒回 500 的请求**看起来最"并行"**，正好把这一节要测的东西掩盖掉。
cns["profile_context"] = lambda uid: ("", [])
cns["profile_after_turn"] = lambda uid, source_turn: None
cns["profiles"] = type("_P", (), {"entries": lambda self, uid: []})()
# E2：同上，这一节测并发墙钟，不能被一个后台线程搅进来。
cns["remember_turn"] = lambda *a, **k: None


def _slow_run(t, a, q, h, an="", stream=False, memories="", profile="",
              gather_only=False, files=""):
    """慢在**取数**这一步 —— 循环里真正花时间的就是它（真实实现里是 DeepSeek 的
    requests.post，timeout=120）。

    ⚠️ 形状**必须**是生成器、且收 `gather_only`：G1 之后端点调的是
       `for ev in run_tool(..., gather_only=True)`（`run_tool_sync` 已经不是端点的路了，
       它现在的身份是测试夹具 + 老路的参照实现）。名字/形状不对 → NameError 或 TypeError
       → 秒回 500 → 正好落进下面那个"假并行"的坑里，把这一节要测的东西掩盖掉。
    ⚠️ yield 的那条 `done`/`observation` 必须**跟真 run_tool 同形**（含 C3 的
       retrieval_path）——少一个键又是 KeyError 秒回。
    """
    time.sleep(SLEEP)
    if gather_only:
        yield {"type": "observation", "tool": t,
               "chunks": [{"title": "温跃层是什么", "score": 0.9, "n_merged": 1,
                           "ids": [757], "text": "正文"}],
               "text": "CTX", "retrieval_path": "rerank"}
        return
    yield {"type": "done", "chunks": [], "answer": "ok",
           "tool_result": "", "retrieval_path": "rerank"}


cns.update({
    "run_tool": _slow_run,
    # ★ G1：生成由循环收尾那一次做（取数那步 gather_only=True 不生成）。
    "rag_prompt": lambda q, ctx, h=None, an="", memories="", profile="", files="": [
        {"role": "user", "content": q}],
    "chat_prompt": lambda q, h=None, memories="", profile="", files="": [
        {"role": "user", "content": q}],
    "_generate": lambda msgs, tag, stream=False: iter([("done", "ok")]),
    "_parse_answer": lambda raw: raw,
    "trim_history": lambda h: h,
    "think_question": lambda q, h=None: "",
    "route_tool": lambda q, h=None, a="", observations="", files_hint="": {
        "tool": "search_knowledge", "args": {},
        "args_json": "{}", "raw": "{}",
        "by_fallback": False},
    "log_turn": lambda rec: None,
    # E1-b：端点要 sessions。真是真的 Request，但**没有中间件**
    # → request.state.uid 取不到 → _uid() 返回 ""，一样落在这个替身上。
    # 这一节测的是并发，不是会话；给个只会点头的替身。
    "sessions": FakeSessions(),
})

try:
    import uvicorn
    from fastapi import FastAPI
    import requests

    capp = FastAPI()
    capp.post("/chat")(cns["chat_endpoint"])

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    PORT = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(capp, host="127.0.0.1", port=PORT, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()

    url = f"http://127.0.0.1:{PORT}/chat"
    served = []
    for _ in range(150):                      # 等它起来
        try:
            requests.post(url, data={"question": "x", "deep_think": "0"}, timeout=SLEEP + 5)
            break
        except Exception:
            time.sleep(0.2)

    def fire(i):
        # ⚠️ 每个请求的实况都记下来。第一版这里只记总墙钟，跑出个 0.0s
        #    —— 快得不合物理（每个请求都要 sleep 2.5s），说明请求根本没跑成，
        #    而测试却报了绿。**测试自己不报告细节，就会变成假绿。**
        t = time.perf_counter()
        try:
            r = requests.post(url, data={"question": "x", "deep_think": "0"},
                              timeout=SLEEP * 4)
            served.append({"i": i, "secs": time.perf_counter() - t,
                           "code": r.status_code, "len": len(r.content)})
        except Exception as e:
            served.append({"i": i, "secs": time.perf_counter() - t, "err": repr(e)[:80]})

    t0 = time.perf_counter()
    ts = [threading.Thread(target=fire, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    server.should_exit = True

    detail = "; ".join(f"#{s['i']} {s['secs']:.1f}s HTTP{s.get('code', '?')} {s.get('len', 0)}B"
                       + (f" 出错 {s['err']}" if "err" in s else "") for s in served)
    # 串行 = 2×SLEEP ≈ 5.0s；并行 = SLEEP ≈ 2.5s。3.8s 是安全的分界线。
    check(f"两个并发请求能重叠（墙钟 {wall:.1f}s < {SLEEP*2-0.7:.1f}s；串行会是 {SLEEP*2:.1f}s）",
          wall < SLEEP * 2 - 0.7 and len(served) == 2, f"墙钟 {wall:.2f}s | {detail}")
    # 假绿的哨兵：每个请求自己也得真的花掉 SLEEP（说明 run_tool 真被调到了）
    check("每个请求都真的跑到了 run_tool（不是秒回的错误页）",
          len(served) == 2 and all(s["secs"] >= SLEEP * 0.9 for s in served), detail)
except ImportError as e:
    check("并发测试能跑（需要 uvicorn/requests）", False, repr(e))


# ============================================================================
print("\n=== 6. 不许有裸 except: ===")
# 裸 except 连 KeyboardInterrupt / SystemExit 一起吞，而且**假装成"什么都没发生"**。
# 已知两处：main_web.py:591（历史解析）、OREantest.py:407（集合存在性判断）。

bare = []
for p in (WEB, ENGINE_LOCAL, ENGINE_ONLINE, ORACLE):
    tree = ast.parse(Path(p).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            bare.append(f"{p.name}:{node.lineno}")
check("没有裸 except:", not bare, " → ".join(bare))


# ============================================================================
print("\n=== 7. eval_generation 取 gold 失败时不许静默吞掉（D1 步骤 5）===")
# 原来那是 `except Exception: pass`。它吞掉的**不是"跳过这题"，而是"降级伪装成正常"**：
#   gold="" → gold_all=None → 要点抽不出来 → coverage=None、gold_full=None，
# 而 CSV 里那两格看起来只是"空的"，跟"这题本来就抽不到要点"长得一模一样。
# 最典型的触发：难题集 eval_set_hard.jsonl 的行只有 idxs、没有 idx → KeyError，每条都中。
#
# 静态查（跟第 1 节同一个理由）：真跑一遍要连 Milvus + 调云端裁判，几十秒起步还抢锁，
# 而"这个 except 有没有留痕"完全由源码决定，跟运行时无关。

EVAL_GEN = BASE / "eval" / "eval_generation.py"
_gen_tree = ast.parse(EVAL_GEN.read_text(encoding="utf-8"))

# 找出所有"函数体里出现 kb[...] 下标"的 try —— 那就是取 gold 的那一处
_gold_tries = []
for node in ast.walk(_gen_tree):
    if not isinstance(node, ast.Try):
        continue
    body_src = ast.dump(ast.Module(body=node.body, type_ignores=[]))
    if "'kb'" in body_src or '"kb"' in body_src:
        _gold_tries.append(node)

check("找得到取 gold 的那个 try", len(_gold_tries) == 1,
      f"找到 {len(_gold_tries)} 处（改过结构就得同步改这条测试）")

if len(_gold_tries) == 1:
    _t = _gold_tries[0]
    check("它只有一个 except 分支", len(_t.handlers) == 1, f"{len(_t.handlers)} 个")

    _h = _t.handlers[0]
    _hsrc = ast.dump(ast.Module(body=_h.body, type_ignores=[]))

    # ① 必须把异常对象绑出来（`except Exception as e`）—— 不绑就没法记"为什么失败"
    check("except 绑定了异常对象（as e）", _h.name is not None, f"name={_h.name}")
    # ② 必须调 applog.log_degraded —— C3 定的规矩，降级一律走这个统一出口
    check("except 里调了 applog.log_degraded", "log_degraded" in _hsrc, _hsrc[:200])
    # ③ 绝不能只有一个 pass —— 那正是这次要拆掉的东西
    check("except 不是一句 pass 了事",
          not (len(_h.body) == 1 and isinstance(_h.body[0], ast.Pass)), _hsrc[:200])

# ④ 光记日志不够：CSV 里得有列，跑完能事后对账（否则只有当场看控制台的人才看得见）
_fields = [n for n in ast.walk(_gen_tree)
           if isinstance(n, ast.Assign)
           and any(getattr(t, "id", "") == "FIELDS" for t in n.targets)]
check("FIELDS 里有 gold_miss 列",
      bool(_fields) and "gold_miss" in ast.dump(_fields[0]), "FIELDS 没找到或没这一列")


# ============================================================================
print("\n=== 8. BM25 只补料不投票（B1 复活赛）===")
# B1 当年把 BM25 当"第三路"塞进 RRF 投票，结果 hit@8 最高、all@8 最低：
# 一个只认字面词的检索器投票，会挤掉真正该留下的条目。复活赛改成"只补料"——
# BM25 命中只丢进 rerank 的候选池，能不能留下由 reranker 说了算。
#
# 这一节把那个设计**钉死成断言**，因为它是"看起来很合理但其实有害"的那种改动：
# 后来任何人顺手把 BM25 加回 rrf_fuse_lists，尺子会先亮红灯。

EVAL_RET = BASE / "eval" / "eval_retrieval.py"
_oracle_src = ORACLE.read_text(encoding="utf-8")
_ret_src = EVAL_RET.read_text(encoding="utf-8")
_oracle_tree = ast.parse(_oracle_src)
_ret_tree = ast.parse(_ret_src)


def _default_of(fn_name, arg_name, tree):
    """取某个函数形参的默认值（字面量）。取不到返回 None。"""
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            for a, d in zip(n.args.args[len(n.args.args) - len(n.args.defaults):],
                            n.args.defaults):
                if a.arg == arg_name:
                    return getattr(d, "value", None)
    return None


# ① 函数默认值保持关闭 —— 只有显式传参才改行为。
#    这是"先量后改"的护栏：sweep / probe / eval_generation 这些**量尺子的人**不传参，
#    于是它们量到的永远是不带补料的那条基线，历史数字不会因为上线而悄悄失效。
check("rerank_search 的 bm25_pool 默认 0（不传 = 老行为）",
      _default_of("rerank_search", "bm25_pool", _oracle_tree) == 0,
      f"默认值是 {_default_of('rerank_search', 'bm25_pool', _oracle_tree)!r}")

# ② 三个线上调用点**必须**传，而且必须取值一致。
#    2026-09-19 之前这条断言的期望是反的（"都没传"）——那是测量期的护栏。
#    量完上线了，护栏跟着翻面：现在要防的是**三处取值不一致**。
#    为什么这条比"传没传"更重要：网页走 main_web、云端走 online、本地走 Ocean_RAG，
#    三处的检索必须一模一样。取值一旦分叉，"网页上答得对、命令行答得错"
#    会变成一个没有报错、没有日志、只能靠人肉对比才发现的 bug。
_online_callers = {}
for _p in (BASE / "app" / "services" / "retrieval.py", ENGINE_LOCAL, ENGINE_ONLINE):
    _t = ast.parse(_p.read_text(encoding="utf-8"))
    for _n in ast.walk(_t):
        if isinstance(_n, ast.Call) and getattr(_n.func, "id", "") == "rerank_search":
            for k in _n.keywords:
                if k.arg == "bm25_pool":
                    # 取值必须是那个常量名，不许有人手写一个数字进来
                    _online_callers[_p.name] = getattr(k.value, "id", repr(k.value))
check("线上三个调用点都传了 bm25_pool", len(_online_callers) == 3,
      f"传了的：{_online_callers}")
check("三处取值一致（都是同一个常量名）",
      len(set(_online_callers.values())) == 1,
      f"取值分叉：{_online_callers}")
# ③ 那个常量必须存在，且值就是扫出来的 10
_bpp = [n for n in ast.walk(_oracle_tree)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "BM25_POOL_PROD" for t in n.targets)]
check("OREantest 里有 BM25_POOL_PROD 常量",
      bool(_bpp) and getattr(_bpp[0].value, "value", None) == 10,
      f"没找到，或值不是 10（扫出来的上线值，改它得先重扫）")

# ③ 索引缺失必须留痕（不能"以为在补料，其实一条没补"）
_seq = [n for n in ast.walk(_oracle_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "load_bm25_index"]
check("找得到 load_bm25_index", len(_seq) == 1, f"找到 {len(_seq)} 处")
if len(_seq) == 1:
    _ssrc = ast.dump(_seq[0])
    check("索引不存在时调了 applog.log_degraded", "log_degraded" in _ssrc, _ssrc[:200])
    # 缓存写法是 `_BM25_INDEX[key] = idx` → 一次 Subscript 赋值（失败时 idx=None 也照样缓存）
    check("失败也缓存（None），不每问一题重读盘",
          any(isinstance(x, ast.Assign) and "Subscript" in ast.dump(x.targets[0])
              for x in ast.walk(_seq[0])), _ssrc[:300])

# ④ ★ 核心：开补料那一段**不许出现任何 RRF 融合**
_rr = [n for n in ast.walk(_oracle_tree)
       if isinstance(n, ast.FunctionDef) and n.name == "rerank_search"]
check("找得到 rerank_search", len(_rr) == 1, f"找到 {len(_rr)} 处")
if len(_rr) == 1:
    _blocks = [n for n in ast.walk(_rr[0])
               if isinstance(n, ast.If) and "bm25_pool" in ast.dump(n.test)]
    check("找得到 if bm25_pool > 0 那一段", len(_blocks) == 1, f"找到 {len(_blocks)} 处")
    if len(_blocks) == 1:
        _bsrc = ast.dump(_blocks[0])
        check("补料段调了 bm25_supplement", "bm25_supplement" in _bsrc, _bsrc[:200])
        check("★ 补料段里没有任何 rrf 融合（只补料、不投票）",
              "rrf" not in _bsrc.lower(), _bsrc[:300])

# ⑤ E 路必须显式开 —— 没加 --bm25-pool 时输出跟以前逐字一致
_bp = [n for n in ast.walk(_ret_tree)
       if isinstance(n, ast.Assign)
       and any(getattr(t, "id", "") == "BM25_POOL" for t in n.targets)]
check("eval_retrieval 里 BM25_POOL 默认 0",
      bool(_bp) and getattr(_bp[0].value, "value", None) == 0,
      "没找到 BM25_POOL 或默认值不是 0")


# ============================================================================
print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")
sys.exit(1 if fails else 0)
