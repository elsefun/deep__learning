import json
import textwrap
import threading          # E2：记忆抽取丢后台线程（理由见 remember_turn）
import time
import traceback          # C3：顶层 catch-all 要留堆栈（以前只留 repr(e)，链全丢）
import uuid               # E1：给没带 cookie 的浏览器现生成一个 uid（认人用）
from pathlib import Path

from fastapi import FastAPI,Form,Request
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from ingest.OREantest import *
from core import agent_tools  # 纯函数工具（算术 / 单位换算）：没 IO、没模型、没数据库
from core import applog  # C3：运维日志（logs/app.log）。跟 logs/turns.jsonl 分工见该文件头
# C1 上下文组装（纯函数，无 IO 无模型）：跨 chunk 拼接 + 按块裁剪 + 溯源标 title。
# 放这一层是因为"检索结果怎么组装成资料"是两个引擎【共用】的事 ——
# 云端和本地只在"预算多少"上不同，拼法必须一模一样，否则会长出两套逻辑。
from core.context_builder import (build_context, recall_for, render_document_tool,
                             render_context, trim_by_blocks)   # G1：循环合并多步资料要用后两个
# G4 `list_topics` 的目录（纯模块：只读一个**离线生成**的静态 json，不连库、不加载模型）。
# ★ 为什么目录必须离线生成、运行时只读：现算的话用户问两次得到两份不一样的清单，
#   而那清单本身又变成了编造物 —— 这个工具的全部意义就是"清单是固定的、可核对的"。
#   挖法见 _mine_topics.py / _name_topics.py 的文件头。
from core.kb_topics import list_topics, render_topics_tool
# E1 服务端会话（纯模块，不连 Milvus 不加载模型）。cookie 名和有效期定义在那边，
# 不在这边 —— 种 cookie 的地方和读它的地方必须用同一个字符串，各写一份就是等着漂移。
# ★ UID_PINNED 也住那边：迁移脚本（_migrate_uid.py）和这个中间件必须用**同一个**身份字符串，
#   而迁移脚本**不能** import 本文件（那会加载模型 + 抢 Milvus 锁）。见 session.py 里的注释。
from core.session import SessionStore, UID_COOKIE, UID_MAX_AGE, UID_PINNED
# E2/E3 长期记忆（纯模块，同样不连 Milvus 不加载模型）。
# E2 是**只写不读**（先观察它记什么，才谈注入）；E3 开了读取 ——
# 但读只有一条路：下面那个 memory_context（理由见 memory_store.py 文件头）。
from core import memory_store
# F 用户画像（纯模块，同上）。跟记忆**故意不是一回事**：
#   记忆 = 一堆条目、**按需**用余弦召回（有阈值，可能一条都不给）；
#   画像 = 一张固定结构的表、**每轮都注入**（无条件，全给）。
#   为什么必须分成两条通道：画像每轮都在付 prompt 预算，它错了代价更大、而且是**每轮**都在错。
#   重叠时的规矩：**属性/偏好/硬约束住画像，事件/事实住记忆，记忆让路**
#   （见 profile_store.py 文件头 + 下面 memory_context 里那道过滤）。
from core import profile_store

# 全局唯一那个会话仓库。为什么可以是模块级单例：
#   它内部有锁，且**唯一**要保护的资源就是"所有人的会话"这件事本身 ——
#   分不出第二个来，也就不存在"两份实例各管各的"那种漂移。
sessions = SessionStore()

# 同理：记忆仓库也是模块级单例（同一把锁保护同一个文件）。
memories = memory_store.MemoryStore()

# 画像仓库：同一种单例，同一个理由。
profiles = profile_store.ProfileStore()

# ============================================================
#  RAG 引擎开关：决定"生成回答的模型"用云端还是本地（就改这一行）
#    ENGINE = "online"  → DeepSeek 云端：检索仍本地，但完全不加载本地 Qwen，
#                         你的显卡只剩 bge + reranker 两个小模型，真正腾出来
#    ENGINE = "local"   → 本地 Qwen2.5-1.5B（老行为）
#  改完保存、重启 main_web 生效。
# ============================================================
ENGINE = "online"          # ← 想用云端，把 "local" 改成 "online"

if ENGINE == "online":
    from engines.Ocean_RAG_online import *   # 云端：不加载本地 Qwen；长度预算见该文件顶部
    print("[云端] RAG 引擎 = DeepSeek 云端（检索在本地，回答走 API）")
else:
    from engines.Ocean_RAG import *          # 本地：会加载本地 Qwen
    print("[本地] RAG 引擎 = 本地 Qwen2.5-1.5B")



# ============================================================
#  控制台输出过滤器：往 print 里送"模型产出 / 用户输入"之前，先过一遍
#  中文 Windows 的 PowerShell 控制台是 GBK 编码，模型只要吐一个 emoji，print 就抛
#  UnicodeEncodeError —— 日志把正在处理的请求整个搞挂，比不打日志还糟。
#  ⚠️ 这挡的是【运行时】的输出。源码里**写死**的 emoji 它挡不住（print 之前字符串
#     已经存在了），得靠人工避开 —— 上面 ENGINE 判断那两行 print 原先就带着 🌐/🖥️，
#     从 PowerShell 启动时会在 **import 阶段**抛 UnicodeEncodeError，**服务根本起不来**。
#     2026-09-16（C3）已改成 [云端]/[本地]，并钉进 test_degradation.py 第 1 节：
#     凡是"import 期会执行到的 print"，字面量必须 GBK 能编码。
# ============================================================
def _console_safe(text: str) -> str:
    """把字符串压成 GBK 能打出来的样子（emoji 变 ?，中文原样保留）。"""
    try:
        return text.encode("gbk", errors="replace").decode("gbk")
    except Exception:
        return "[输出含控制台无法显示的字符]"


# ============================================================
#  网页端每次模型调用都留下痕迹（调试用）
#  为什么包一层，而不是直接去改引擎里的 chat()：
#    引擎(Ocean_RAG.py / Ocean_RAG_online.py)是命令行那条路也在用的，
#    "日志贴在哪、打不打、打多细"是【网页端】自己的事，不该塞进共用件。
#    包在这一层还有个好处：统一过一遍 _console_safe（模型输出里可能有 emoji）。
#  想知道某次问答到底花在哪：每段日志的标题里带了这次调用耗时。
# ============================================================
def chat_verbose(messages, tag, **kwargs):
    """调 chat()，把参数原样穿透，打完日志后返回原始文本。"""
    t0 = time.perf_counter()
    raw = chat(messages, **kwargs)
    print(f"\n===== [{tag}] {time.perf_counter() - t0:.1f}s =====")
    print(_console_safe(raw))
    return raw


# ============================================================
#  每一轮问答落盘成 jsonl（一行一条，好追加、好 grep、好直接喂给训练脚本）
#  为什么落盘，而不是想办法"把工具调用结果塞回对话历史"：
#    · messages 是标准协议，往里加自定义字段，云端随时可能 400（DeepSeek 尤其严）；
#    · 现在只有一跳工具，回灌进上下文纯属空转 —— 模型看不到未来，也不用看过去那一步。
#    真正需要"回灌"的是【多轮检索循环】（ReAct 的 scratchpad：查一次→不够→换词再查），
#    到那时候按那个形状做才有意义。现在先把数据攒下来（这就是 C3 说的"日志落盘"）。
#  写失败绝不影响问答：日志是副产品，不该把主流程拖下水 —— 所以整段套 try。
# ============================================================
LOG_DIR = Path(__file__).resolve().parent / "logs"


def log_turn(record: dict):
    """把一轮问答追加到 logs/turns.jsonl。任何失败都只打印，不往外抛。"""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[log_turn] 落盘失败（不影响本次问答）：{e!r}")


# ============================================================
#  E2：长期记忆抽取（**只写不读**）
#
#  ★ 这一阶段记忆写完就没人读它 —— 不是没做完，是故意的。
#    记忆污染不可逆（一条错记忆会污染之后**每一次**回答，而答案看起来完全正常），
#    所以先跑一段、`cat logs/memory.jsonl` 看它到底记什么，才谈 E3 开读取。
#    详见 memory_store.py 文件头。
#
#  ★ 为什么只在线云端抽：本地 Qwen2.5-1.5B 的 JSON 服从性撑不住（route_tool 的
#    max_tokens 从 200 提到 400 就是为这个），抽出来多半是一堆解析不了的废话。
#    本地引擎跳过并**留一行痕**，不装作记了。
#
#  ★ 为什么丢后台线程：抽取是一次真实的网络调用，而 DeepSeek 的超时是 **120 秒**。
#    同步做的话，云端抽风时用户要白等两分钟；`/chat`（整页提交那条路）更是会
#    卡在页面渲染之前。丢到后台之后，抽多久、抽不抽得成都跟用户这一轮无关 ——
#    记忆是副产品，就不该出现在用户的等待路径上。
#    代价（已知并接受）：进程退出时可能丢掉最后几条还没写完的记忆。
# ============================================================
MEMORY_ENABLED = (ENGINE == "online")


def _extract_memories(question, answer, uid, source_turn):
    """真的去问一次模型、把结果落盘。**同步函数**（后台线程里跑的就是它）。

    测试直接调这一个 —— 不带线程，行为确定、可断言。

    ★ 2026-10-09 补：**整个函数体套了 try**。
      为什么非要有它：这个函数是在**后台线程**里跑的，而线程体里抛出的异常
      直接打到进程的 stderr，**进不了 app.log**。`remember_turn` 里那个 try
      只兜得住"线程起不起得来"，兜不住"起来了、跑炸了"。
      真出事的症状会是这样：模型本来抽得好好的，某天起一条记忆都不记了，
      而 app.log 干干净净 —— 「坏了」和「这一轮本来就没什么可记的」
      在文件里长得**一模一样**，整个观察期都查不出来。
      这就是 B-11 那条：兜底必须自报家门。
    """
    try:
        raw = chat(memory_store.build_extract_messages(question, answer),
                   temperature=0, max_tokens=300)
        items = memory_store.parse_extraction(raw)
        for it in items:
            # ★ append 返回 "" = 什么都没存。在这一条路上**只可能是重复**：
            #   空文本在 parse_extraction 里已经被滤掉了（见那边的 `if not text: continue`）。
            # ★ 用 log_event（INFO）**不是** log_degraded：重复是**正常事**（用户本来就会
            #   把同一件事说好几遍，而抽取没喂历史、它不知道记过），报成降级 =
            #   日志里全是假警报 = 等于没有日志。跟 test_agent_plumbing.py 那条
            #   "正常情况不许报成降级"的反面对照是同一条规矩。
            # ★ 为什么要留这一行：这一版重复时**不动**已有那条的记忆（不刷 ts），
            #   所以"他最近又提过一次"这件事在 memory.jsonl 里看不见 —— 这是唯一的痕迹。
            if not memories.append(uid, it["text"], it["kind"], source_turn=source_turn):
                applog.log_event(f"记忆重复，跳过：{it['text'][:40]}")
        # ★ 静默失败也要留痕（B-11：兜底必须自报家门）。
        #   判据是"模型吐了东西，但里面连 memories 这个词都没有" ——
        #   正常的 {"memories": []} 含这个词，所以不会误报；而模型开始胡言乱语时，
        #   这里会留下一行，否则症状就是"记忆功能好像没生效"，查都查不出来。
        if not items and raw and "memories" not in raw:
            applog.log_degraded("记忆抽取返回了内容但解析不出 JSON（这一轮不记）", raw[:200])
        return items
    except Exception as e:
        # ★ 返回值故意还是 [] —— 失败时"不记"永远是对的（宁可漏记），
        #   区分失败与"没什么可记"靠的是**上面那行日志**，不是返回值。
        applog.log_degraded("记忆抽取整段失败（这一轮不记）",
                            f"{type(e).__name__}: {e}")
        return []


def remember_turn(question, answer, uid, source_turn):
    """端点调这个：把抽取**丢到后台**，不等它。

    ⚠️ 传进来的 answer 是**最终回答**（错误文案也算）—— 答砸了这一轮同样可能
      装着有用信息（用户那句"不对，我说的 X 是 Y"就在 question 里）。
    """
    if not MEMORY_ENABLED:
        return
    try:
        threading.Thread(
            target=_extract_memories,
            args=(question, answer, uid, source_turn),
            daemon=True,                       # 进程退出时不用等它
        ).start()
    except Exception as e:
        # 起不了线程不该影响这一轮 —— 跟 log_turn 同一条规矩
        applog.log_degraded("长期记忆抽取线程起不来（这一轮不记）", repr(e))


# ============================================================
#  F：用户画像的写入（抽取）
#
#  ★ 跟记忆抽取（上面那一段）**共用同一套纪律**，逐条对得上：
#    · 只在云端抽（本地 Qwen2.5-1.5B 的 JSON 服从性撑不住）；
#    · 丢后台线程（DeepSeek 超时是 120 秒，画像不该出现在用户的等待路径上）；
#    · 函数体整个套 try（线程里抛异常**进不了 app.log**）；
#    · 重复 / 解析不出 / 整段失败，各留各的痕。
#
#  ★ 不一样的地方 —— **抽取时机**：路线图 F3 写的是「每次会话结束时」，
#    但代码里**根本没有「会话结束」这个事件**（session.select 一个字节都不写盘，
#    24 小时自动过期 2026-10-12 被故意删掉）。所以改成两个**真实存在**的信号：
#      ① 用户点了「新对话」或切走会话 → profile_on_leave（那正是"离开这一段"）
#      ② 这一段从上次抽完攒够 MIN_TURNS_TO_EXTRACT 轮 → profile_after_turn
#    ② 是必需的兜底：只靠①的话，用户一直不点「新对话」就永远不更新，
#    整个功能看起来像是坏的（画像一直是空）。
# ============================================================
PROFILE_ENABLED = MEMORY_ENABLED      # 同一个理由：抽取要一次真模型调用


def _extract_profile(uid, dialog, sid, n_turns, source_turn, why):
    """真的去问一次模型、把结果落盘。**同步函数**（后台线程里跑的就是它）。

    :param dialog:      **调用方先取好的快照**（不能在后台线程里现取 ——
                        离开会话那条路上，端点已经切走了，现取会取到**新**那一段）。
    :param n_turns:     抽的时候这一段有几轮 —— 抽成功后写进水位线。
    :param why:         只用来写日志：「离开会话」还是「攒够 N 轮」。事后查
                        "画像怎么这时候长了"时，"是哪个信号触发的"是第一个要看的东西。
    """
    try:
        # ★ 把已有的**长期记忆**喂进去防重复：模型看不到 memory.jsonl，
        #   不告诉它"这件事已经记过了"，它一定会把「用户在做某个项目」再写一遍 ——
        #   那不是模型笨，是我们没告诉它。（提示词里同时写明：固有属性该写就写，
        #   事件/事实才是不许重复的那一类。见 profile_store.PROFILE_SYSTEM。）
        known = [m["text"] for m in memories.list(uid)]
        raw = chat(profile_store.build_profile_messages(dialog, known),
                   temperature=0, max_tokens=300)
        items = profile_store.parse_profile(raw)
        for it in items:
            # ★ 返回 "" = 什么都没存（空值在 parse_profile 里已经被滤掉，
            #   槽位名不认识也会返回 ""）→ 这条路上**只可能是重复**。
            # ★ 用 log_event（INFO）**不是** log_degraded：重复是正常事
            #   （用户本来就会把同一件事说好几遍，而抽取看不到上一次的结论）。
            #   报成降级 = 日志里全是假警报 = 等于没有日志（同 _extract_memories 那条）。
            if not profiles.add(uid, it["slot"], it["value"], source_turn=source_turn):
                applog.log_event(f"画像重复，跳过：{it['value'][:40]}")
        # 静默失败也要留痕（B-11：兜底必须自报家门）。判据同 _extract_memories：
        # 正常的 {"profile": []} 含这个词，所以不会误报。
        if not items and raw and "profile" not in raw:
            applog.log_degraded("画像抽取返回了内容但解析不出 JSON（这一次不记）", raw[:200])
        # ★ 水位线**只在抽成功之后**推进：失败就让它下一轮重试。
        #   失败时推水位线 = 安静地跳过这段时间，而"抽失败"跟"这一段本来就没东西可抽"
        #   在结果上长得一模一样，推了就再也补不回来。
        profiles.set_watermark(uid, sid, n_turns)
        applog.log_event(f"画像抽取完成（{why}）：这一段 {n_turns} 轮，抽到 {len(items)} 条")
        return items
    except Exception as e:
        # 返回值故意还是 [] —— 失败时"不记"永远是对的（宁可漏记），
        # 区分失败与"没什么可记"靠的是**上面那行日志**，不是返回值。
        applog.log_degraded("画像抽取整段失败（这一次不记）",
                            f"{type(e).__name__}: {e}")
        return []


def _spawn_profile_extract(uid, dialog, sid, n_turns, source_turn, why):
    """把画像抽取丢后台，不等它。两个触发点（离开 / 攒够轮数）都走这儿。"""
    if not PROFILE_ENABLED:
        return
    try:
        threading.Thread(
            target=_extract_profile,
            args=(uid, list(dialog), sid, n_turns, source_turn, why),
            daemon=True,                       # 进程退出时不用等它（同 remember_turn）
        ).start()
    except Exception as e:
        # 起不了线程不该影响这一轮 —— 跟 log_turn 同一条规矩
        applog.log_degraded("画像抽取线程起不来（这一次不抽）", repr(e))


def profile_after_turn(uid, source_turn):
    """端点在这一轮收尾时调：攒够 MIN_TURNS_TO_EXTRACT 轮就抽一次。

    ⚠️ 摆在 remember_turn **之后**：那一轮的消息已经进会话了，
       `len(dialog)` 才是"含这一轮"的轮数 —— 水位线记的也是同一个量，
       两处必须数同一件东西，否则"涨了几轮"这个判断会一直差一轮。
    """
    if not PROFILE_ENABLED or not uid:
        return
    sid = sessions.current_sid(uid)
    if not sid:
        return
    dialog = sessions.dialog(uid, sid)
    if profile_store.turns_since(len(dialog), sid, profiles.watermark(uid)) \
            < profile_store.MIN_TURNS_TO_EXTRACT:
        return
    _spawn_profile_extract(uid, dialog, sid, len(dialog), source_turn,
                           f"攒够 {len(dialog)} 轮")


def profile_on_leave(uid):
    """用户点「新对话」或切走会话时调 —— 那正是"离开这一段"这个时刻。

    ⚠️ **必须在真正切走之前调**（端点在 new_session / select **前面**调它）：
      这段对话要作为"上一段"被抽走，切完再取就取到新那一段了。
    ⚠️ 这一段没有新东西就不抽（turns_since == 0）—— 连点两次「新对话」
      不该抽两次，"离开"这个动作本身不是内容。
    """
    if not PROFILE_ENABLED or not uid:
        return
    sid = sessions.current_sid(uid)
    if not sid:
        return
    dialog = sessions.dialog(uid, sid)
    if not dialog:
        return                                  # 空段：离开它什么都没有可抽的
    if profile_store.turns_since(len(dialog), sid, profiles.watermark(uid)) <= 0:
        return
    # 离开时没有"这一轮的时间戳"可用（不是一个提问动作），就用此刻。
    # source_turn 的作用是"追回原始那一轮"，指向最近一轮的附近就够用了。
    _spawn_profile_extract(uid, dialog, sid, len(dialog),
                           time.strftime("%Y-%m-%d %H:%M:%S"), "离开会话")


# 创建FastAPI应用
app = FastAPI(title="Ocean_RAG2Show")
# 模板目录固定指向 web/（index.html 和 4 个 _frag_*.html 都在这里），
# 避免因启动时的工作目录不同导致 Jinja2 找不到模板而报 500
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
templates = Jinja2Templates(directory=str(WEB_DIR))

# 静态资源挂载：Ocean_chat/web/static/ 下的文件用 http://.../static/文件名 访问
# （前端粒子图 logo.png 就靠这个让浏览器读到；目录不存在则自动创建）
static_dir = WEB_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ============================================================
#  启动时初始化向量库 + 嵌入模型
#
#  ★ C3：这两行原先**没有任何保护** —— 任一失败就是一段裸 traceback 甩在控制台上。
#  最常撞的是 Milvus-Lite 的**单进程独占锁**（本项目反复踩的坑）：网页开着的时候
#  去跑 eval_*.py 尺子，或者上次的 python 没退干净，第二个进程必炸，
#  而它抛的 DataDirLockedError 跟"你库被占用了"隔着十万八千里。
#  init_milvus_lite 里已经把锁冲突翻译成人话了（见 OREantest）。
#  这里再补一层：**把"哪一步失败、怎么办"讲清楚**，而不是让它以堆栈形式烂在启动日志里。
#
#  为什么不做"加载失败也硬起服务"的降级：没库没嵌入，这个服务**真的服务不了** ——
#  硬撑着只会把启动期的错误推到请求期，更难查。正确形状是**讲清楚 + 给可操作建议**，
#  然后老老实实退出（非零退出码，让脚本/人一眼看出没起来）。
# ============================================================
try:
    client = init_milvus_lite()
except Exception as e:
    applog.log_exception("启动失败：Milvus 初始化不了", e)
    # 只加"怎么定位 + 堆栈在哪"，**不重复**上面那条 —— init_milvus_lite 已经把
    # 锁冲突翻译成人话了（连同可操作的两条建议）。重复一遍只会让报错更长更难读。
    raise SystemExit(
        f"\n[启动失败] 向量库连不上：{e}\n"
        "  上面那段就是原因和该怎么办；完整堆栈已写进 logs/app.log。\n")

try:
    my_embedding = load_embedding()
except Exception as e:
    applog.log_exception("启动失败：嵌入模型加载不了", e)
    raise SystemExit(
        f"\n[启动失败] 嵌入模型（bge-small-zh-v1.5）加载不了：{e}\n"
        "  · 多半是模型缓存不在或路径不对 —— 缓存目录是 OREantest 里的 _MODEL_CACHE，\n"
        "    应该在 F 盘（绝不放 C 盘）。\n"
        "  · 若是显存不足 —— 先关掉其他占显卡的程序再试。\n"
        "  （完整堆栈已写进 logs/app.log）\n")

collection_name = COLLECTION_NAME   # 跟随 OREantest 顶部 BUILD_TAG：_v2=新库；想切回老库把它改 ""

# ============================================================
#  短期记忆的长度策略（前端 index.html 里有一份同款，两边各裁一刀）
#  分层：这里是【策略】——决定"留多少、怎么丢"；各引擎文件顶部是【硬上限】
#        （local→max_Qwen_allow / online→MAX_INPUT_CHARS），它们还会再砍一刀兜底。
#
#  为什么不按"轮数"裁：一轮的体积能差几十倍——"你好"是一轮，
#  "请详细解释温跃层的形成机制"也是一轮。按轮数砍，要么浪费预算、要么照样超；
#  按字符（≈token）砍，才能把预算用满又刚好不超。
#  （原来的 memory_list = [] 是服务端记忆的残留，没人用，一并删了——服务端是无状态的）
# ============================================================
HISTORY_MAX_CHARS = 6000    # 历史总预算（字符数 ≈ token 数）
HISTORY_KEEP_TURNS = 2      # 最近 2 轮（4 条消息）无论如何都留着


def _history_chars(msgs) -> int:
    """历史一共占多少字符。中文大约 1 字符 ≈ 1 token，所以拿字符数当 token 预算用。"""
    return sum(len(str(m.get("content", ""))) for m in msgs)


def trim_history(history_msgs):
    """把历史裁到预算内：从最老的【整轮】开始丢，最近 HISTORY_KEEP_TURNS 轮保底不动。

    必须成对丢（user+assistant 一起），否则会剩一个孤立的 assistant 消息开头，
    模型会以为轮到自己接话，答非所问。

    下一步的升级点：丢掉的轮次别硬扔，压成一句摘要（那才叫真正的"记忆压缩"）。
    现在先硬丢——等日志（C3）告诉你真实对话到底多长，再决定值不值得做。
    """
    msgs = [m for m in history_msgs if isinstance(m, dict)]   # 防御：前端传来的可能不干净
    keep = HISTORY_KEEP_TURNS * 2
    while len(msgs) > keep and _history_chars(msgs) > HISTORY_MAX_CHARS:
        del msgs[0:2]        # 成对丢掉最老的一轮
    return msgs


# ============================================================
#  工具表 —— 这是 agent 的"工具箱"，也是路由的说明书
#  加一个新工具 = 往 TOOLS 里加一条 + 在 run_tool 里接一个分支，别的都不用动。
#  提示词是从这张表自动生成的（build_router_prompt），所以表格和提示词永远不会对不上。
# ============================================================
TOOL_SEARCH = "search_knowledge"
TOOL_READ = "read_document"
TOOL_TOPICS = "list_topics"
TOOL_ASK = "ask_user"
TOOL_DIRECT = "direct_answer"
TOOL_CONVERT = "convert_units"
TOOL_CALCULATE = "calculate"

TOOLS = {
    TOOL_SEARCH: {
        "desc": "在本地海洋知识库检索资料。凡是海洋、海水、海洋生物、海洋地质、"
                "海洋环境、海洋工程这类问题，一律用它，不要自己凭记忆答。"
                "top_k 可选：想要几份资料，不填默认 8，最多 20。",
        "args": '{"query": "检索用的关键词", "top_k": 8}',
    },
    # ★ read_document：跟 search_knowledge 一样要查库，但给的东西**不是一回事** ——
    #   检索给的是【片段】（top-8 份资料，每份几块，全加起来仍是全库的零头），
    #   精读给的是【一整篇】。它是多跳的前提：没有"读全一篇"这一步，
    #   以后循环里每一步都只是在重新检索片段 —— 问四次同一件事。
    #   ★ 描述里必须写清"标题从哪来"：模型手上唯一有的标题，就是资料卡片上
    #     「出自问题：XXX」后面那串字。不告诉它，它会自己编一个标题。
    TOOL_READ: {
        "desc": "把某一份资料**整篇**读回来（不是片段）。『标题』就是资料卡片上"
                "「出自问题：」后面那串字，照抄。当用户说『把这篇展开讲讲』"
                "『那篇的完整内容』『刚才那份资料再详细点』，或者检索回来的片段"
                "明显不够用时，用它。",
        "args": '{"title": "资料卡片上「出自问题：」后面的那串字"}',
    },
    # ★ list_topics：不查库、不调模型，读的是一张**离线生成**的目录。
    #   它挡的是"编造" —— 用户问「你这儿都有哪些资料」时，模型现在只能编一个假清单，
    #   而"库里有什么"本该是最硬的事实来源（「知识库 > 记忆 > 模型」）。
    #   ★ 描述里必须点明"这是目录、不是资料"：不写清的话模型会以为拿到了一批资料，
    #     直接拿方向名当知识回答（它会很自然地写成"关于深海矿产，我了解到…"）。
    TOOL_TOPICS: {
        "desc": "列出知识库里有哪些**方向**的资料（一张目录：方向名 + 各有多少个问题）。"
                "★ 这**不是**资料本身，只有方向名，没有正文。**只在用户问『整个知识库』"
                "覆盖哪些方面**时用它（『你都能查哪些方面』『你的知识库覆盖什么』）。"
                "★ 反过来 —— 用户问**某个具体题目**有没有资料（『有没有关于黑碳的资料』），"
                "那是问**真内容**，一律用 search_knowledge：拿方向名去回具体题目，"
                "会让用户以为库里没有（目录里只有 30 个粗方向，没列出来 ≠ 没有）。",
        "args": '{}',
    },
    # ★ ask_user：全工具箱里**唯一一个不查任何东西**的工具 —— 它不产生 observation，
    #   而是**产生一个新的 user turn**（B 档）。它补的是"问题本身就缺信息"那个真空：
    #   用户问「它的深度呢」时，"它"指谁既不在库里、也不在记忆里 ——
    #   检索只能瞎猜（拿"它 深度"去搜），闲聊更糟（会顺着编一个具体的它出来）。
    #   用户 2026-10-15 拍板："反问用户确实可以有"。
    #   ★ 描述里必须把"能查到的就先去查"写死：不写的话小模型会把反问当省事的路子，
    #     每遇到一个含糊的说法就问回去 —— 那正是"限量"要压住的病。
    TOOL_ASK: {
        "desc": "【反问用户】用户这句话**缺了关键信息、不问他一句就没法答**时用它。"
                "典型场景：他说『它的深度呢』但『它』指谁说不清（上一轮聊过好几个"
                "不同的东西）；或者句子短到根本看不出在问什么。"
                "★ 这是**最后手段**：只要资料里可能查得到，一律用 search_knowledge，"
                "查不到再反问 —— 反问他一句，是把活推回给他，能自己查就别推。"
                "★ 一段会话里最多反问一次，额度用完了会自动降级成检索。",
        "args": '{"message": "要原样念给用户听的那句话，完整的一句反问"}',
    },
    TOOL_DIRECT: {
        "desc": "不查资料，直接回答。用于打招呼、闲聊，以及和海洋无关的通用问题。",
        "args": '{}',
    },
    # 下面两个是"纯函数工具"：不查库、不调模型，进去一个参数出来一个结果。
    # 它们的价值不在"能做模型做不到的事"，而在【把模型爱编的那部分事实挪出来】——
    # 让 1.5B 记住"1 节 = 1.852 km/h"就是让它在编（它会给你一个很像真的错数）。
    TOOL_CONVERT: {
        "desc": "把数值从一个单位换算成另一个单位。用户问『X 相当于多少 Y』"
                "『换算一下』这类问题时用它，不要自己背换算系数。支持长度、速度、"
                "质量、温度、时间、面积、体积、压力、比例、角度；单位写中文"
                "（节、海里、摄氏度）或英文缩写（kn、nmi、C）都行。",
        "args": '{"value": 20, "from_unit": "节", "to_unit": "km/h"}',
    },
    TOOL_CALCULATE: {
        "desc": "算一个纯数字的算式（支持 + - * / // % ** 和括号）。涉及多位数的"
                "乘除、百分比、几次方时用它，不要心算。只能算数字，不能带单位或文字。",
        "args": '{"expression": "3.6e8 * 3.8"}',
    },
}

# 「纯函数工具」：名字 → 实现。这类工具的处理是同一个模子（执行完再过一遍生成），
# 所以不用在 run_tool 里一个工具写一个分支 —— 加一个工具只要在这张表加一行。
PURE_TOOLS = {
    TOOL_CONVERT: agent_tools.convert_units,
    TOOL_CALCULATE: agent_tools.calculate,
}


def build_router_prompt():
    """把 TOOLS 表渲染成路由用的系统提示词 —— 单一数据源，以后加工具不用手改提示词。"""
    lines = [
        "你是一个工具路由器，只做一件事：从下面的工具里挑一个，输出一行 JSON。",
        "",
        "可用工具：",
    ]
    for name, spec in TOOLS.items():
        lines.append(f'  - "{name}"：{spec["desc"]}')
        lines.append(f'      参数格式：{spec["args"]}')
    lines += [
        "",
        "输出格式（只允许 JSON，不要解释、不要思考过程、不要 markdown 代码块）：",
        '{"tool": "工具名", "args": {参数}}',
        "",
        "例子：",
        '  用户：你好呀                → {"tool": "direct_answer", "args": {}}',
        '  用户：波浪破碎怎么影响混合？  → {"tool": "search_knowledge", "args": {"query": "波浪破碎 海洋上层混合"}}',
        '  用户：今天天气如何           → {"tool": "direct_answer", "args": {}}',
        # 带参数的例子：小模型看"该怎么写"比看"参数说明"管用得多 ——
        # 光写一句"top_k 可选"它多半照抄默认值，给个例子才会真去改这个数。
        '  用户：多给我几份珊瑚白化的资料 → {"tool": "search_knowledge", "args": {"query": "珊瑚白化 影响因素", "top_k": 15}}',
        # ★ read_document 的例子**必须给**：它的参数是个"从资料卡片上抄下来的标题"，
        #   光看参数说明小模型会自己编一个像样的标题，而不是去抄手上那张卡片。
        '  用户：把刚才那篇珊瑚白化的完整内容给我 → '
        '{"tool": "read_document", "args": {"title": "珊瑚白化是怎么回事？"}}',
        # ★ list_topics 的例子也得给：它的描述里有一句"这不是资料本身"，
        #   光看那句小模型容易理解成"那我还是别选它了"。给个正例才知道什么时候该选。
        '  用户：你这儿都能查哪些方面的资料？ → {"tool": "list_topics", "args": {}}',
        # ★★ 边界例（这条是 _probe_route.py 抓出来的，别删）：
        #   list_topics 的描述第一版里把「有没有关于 XX 的资料」也写成了触发词 —— 错的。
        #   那句话问的是【有没有这份真内容】，该去检索；选 list_topics 只会回一张方向清单，
        #   用户要的正文一个字都没有，而且听起来像"库里没有"（踩中护栏②，最难发现的那种错）。
        #   光把描述改对不够 —— 例子是小模型真正照抄的东西，所以这里摆一条**反例**。
        '  用户：你库里有关于黑碳的资料吗？ → '
        '{"tool": "search_knowledge", "args": {"query": "黑碳 海洋沉积"}}',
        # ★ ask_user 的例子得给**两个**：一个正的（什么时候该反问），
        #   一个反的（看着含糊、其实该检索）—— 这个工具最危险的方向是"太爱用它"。
        '  用户：它的深度呢？（上一轮聊过珊瑚白化和黑碳两篇，没说清"它"是哪个） → '
        '{"tool": "ask_user", "args": {"message": "你说的『它』是哪一篇？是刚才那篇珊瑚白化，还是黑碳那篇？"}}',
        # ↑ 反例：这句话一样含糊，但**库里有确定答案**（黑碳那篇讲的就是沉积深度），
        #   该去查而不是问回去 —— 问回去等于承认"我连你问的是哪个都没找"。
        #   小模型最容易在这里学到错误示范（"含糊 → 反问"），所以必须摆一条反的。
        '  用户：那个东西有多深？ → '
        '{"tool": "search_knowledge", "args": {"query": "黑碳 沉积深度"}}',
        '  用户：20 节是多少 km/h？     → {"tool": "convert_units", "args": {"value": 20, "from_unit": "节", "to_unit": "km/h"}}',
        '  用户：海洋面积约 3.6 亿平方公里，平均水深约 3.8 千米，海水总量多少立方公里？'
        ' → {"tool": "calculate", "args": {"expression": "3.6e8 * 3.8"}}',
    ]
    return "\n".join(lines)


# 路由失败时的关键词兜底。注意加了"海洋相关"的判定要够长，千万别放单个"海"字
# —— "上海天气"也会撞上它，那是把闲聊误判成检索。
OCEAN_HINTS = ("海洋", "海水", "海浪", "波浪", "潮汐", "海啸", "海底", "海岸", "洋流",
               "珊瑚", "鲸", "海豚", "渔业", "盐度", "温跃层", "深海", "海冰", "海平面")


# ------------------------------------------------------------
#  给模型看的"短历史" —— 深度思考和路由共用同一个
#  追问场景："那它的深度呢？"只看这一句根本不知道在聊什么 → 必然判错。
#  所以喂最近几轮，但每条只留开头一小段：这两个调用要的是"话题"，不是"细节"，
#  把上一轮的长篇回答整段塞进来反而会干扰它判断。
# ------------------------------------------------------------
ROUTER_HISTORY_TURNS = 2      # 看最近几轮
ROUTER_HISTORY_CHARS = 200    # 每条历史只留开头这么多字
ROUTER_MAX_TOKENS = 400       # 路由输出的 token 上限，为什么不是 200 见 route_tool

# ★ ask_user 的额度：**一段会话最多反问一次**（B 档定死的）。
#   为什么必须限量：反问是"把活推回给用户"，一次是贴心，两次就变成这人怎么老不把话说完。
#   数放在 SessionStore 里按段记账（session.py 的 take_ask），不是按进程、也不是按全局 ——
#   "一段会话"才是用户心里的那个单位，换一段新对话就是谈新的事情。
ASK_USER_PER_SESSION = 1


# ------------------------------------------------------------
#  ★ G1：agent 循环本体的四个旋钮（2026-10-17）
#
#  循环要解决的**不是**"多跳"，是"聚焦"。这一轮实测把两件事都量出来了：
#    · 多跳净值 ≈ +3 个百分点，而"单纯多喂 4 块上下文"值 +11 —— 多跳在这套语料上不值钱；
#    · MH04 是最典型的失败样本：gold 明明在上下文里（b_in_hop=True），hop2 覆盖度却是 0
#      —— **一次塞 12 块，第 9~12 块基本被无视。**
#  所以循环的卖点是：把第二次取数做成**单独一步**，让最后一次生成面对一份小得多、
#  聚焦得多的上下文；顺带第一次让模型在"缺什么"上有发言权（它看得到上一步拿到了什么）。
# ------------------------------------------------------------
#  ★★ `AGENT_LOOP` 挂**引擎**：只有云端才跑循环，本地保持单跳。
#     为什么（不是偷懒，是实测）：循环每一轮都要模型吐一行合法 JSON 当"下一步指令"，
#     而 Qwen2.5-1.5B 的 JSON 服从性本来就撑不住 —— 路由那一步现在就已经常走关键词兜底。
#     本地开循环的真实后果是：**多花一次本地推理（显卡上几秒），换回来的大概率还是一个
#     兜底结果**（兜底 = 模型没吐出合法 JSON，循环立刻收手）。白等 + 白算，还不一定更好。
#     现有证据不足以说"本地开循环会变差"，但足以说"**本地开循环买不到东西**"。
#     ⚠️ 所以这不是"以后记得补上"的 TODO，是**量过之后定的界**：真要在本地开，先拿
#        `eval_multihop.py` 那套量一遍净值，别凭感觉翻。
#     同款取舍的先例：`MEMORY_ENABLED = (ENGINE == "online")`（记忆抽取同理）。
AGENT_LOOP = (ENGINE == "online")   # 循环总开关。★ False ⇒ 与 G1 之前的行为**逐字等价**（尺子钉着它）
MAX_STEPS = 2              # 最多"取数"几步（用户 2026-10-17 拍板；路线图原定 4）
GATHER_TOOLS = (TOOL_SEARCH, TOOL_READ)   # 只有这两个工具会"取资料"，资料进最终上下文
# ★ G2（2026-10-18）：动作工具 —— 执行完**还能继续**，跟终止信号不是一回事。
#   修的是这个 bug：以前「不是取数工具」被一律当成"模型说够了"，于是第 2 步选 calculate
#   会**直接 break、计算根本不执行**，而且日志里照样记着一行 calculate（看不出来）。
#   ★ 判据不是"取不取数"，是「**执行完还能不能继续**」——
#     `ask_user`/`list_topics` 也不取数，但它们自己会出答案，所以仍然是终止。
ACTION_TOOLS = (TOOL_CALCULATE, TOOL_CONVERT)
LOOP_TOOLS = GATHER_TOOLS + ACTION_TOOLS   # 只有它们能让循环继续；其余 = 终止信号
MAX_ACTION_STEPS = 2       # 动作步上限（★ 不占取数步数，用户 2026-10-18 拍板）
OBS_MAX_CHARS = 1200       # ★ 回灌给【路由器】的观测总长 —— 不是给生成的！（见 _router_observation_block）
OBS_ITEM_CHARS = 200       # 单份资料的摘要截断（路由器要的是"查到什么主题"，不是正文）
# ★ 留一行痕：本地引擎时"循环没跑"和"循环跑了但每步都收手"在日志里长得一模一样，
#   这一行是唯一能一眼分清的地方。（同 ENGINE 那两行 print 的理由。）
#   不用 emoji：中文 Windows 的 PowerShell 是 GBK，import 期打 emoji 会让服务起不来。
print("[循环] agent 循环 = " + (f"开（最多 {MAX_STEPS} 步）" if AGENT_LOOP else "关（单跳）"))


def _recent_turns(history_msgs, turns=ROUTER_HISTORY_TURNS,
                  max_chars=ROUTER_HISTORY_CHARS):
    """把历史压成"给模型看的短历史"：最近几轮、每条只截开头一小段。"""
    out = []
    for m in (history_msgs or [])[-turns * 2:]:
        out.append({"role": m.get("role", "user"),
                    "content": str(m.get("content", ""))[:max_chars]})
    return out


def _router_history_block(history_msgs, turns=ROUTER_HISTORY_TURNS,
                          max_chars=ROUTER_HISTORY_CHARS):
    """★ 给路由用的历史：压成**一段文本**放在 user 侧，**不还原成 assistant 消息**。

    跟 `_recent_turns` 只差这一点（一个是消息列表、一个是字符串），
    但这一点是实测买来的 —— 2026-10-16 `_probe_route.py` + 真机复现：

      把历史还原成真的 assistant 消息时，模型**会接着往下写那条消息**，而不是吐 JSON。
      触发场景不是假设，而且正好砸在 `list_topics` 上（它的回答本身就是一张 30 行清单）：
        同一段会话里用户再问一次"你都能查什么" → 路由器把上一轮的清单**续写**下去：
          raw = "知识库共 24963 个中文问题…\n1. 沉积物粒度…\n…22. 海洋碳循环与碳汇（1044"
        ① 它不是 JSON → 解析失败 → 关键词兜底 → `direct_answer`
           （用户问覆盖范围，结果连目录都没拿到；`by_fallback=True` 是唯一的线索）
        ② 200 字的截断点**之后全是编的**：它照着前 6 项真名续造了第 7~30 项。
           实测第 7 项它写"海洋碳循环与生物泵（1073）"，真实是
           "分子标记、遗传多样性与环境DNA（1013）" —— 一个工具存在的全部意义
           就是"清单固定、可核对"，这里却由路由器现编了一份，比不做还糟。

    ★ 为什么本文件早就该这么写：`route_tool` 里那段注释（分析为什么不装成 assistant）
      说的**就是同一个机制** —— "装成 assistant，小模型容易顺着往下接着分析，
      而不去吐 JSON，放在 user 这一侧服从性明显更高"。
      当时只把【分析】挪了出来，【历史】还留在 assistant 侧，于是同一个坑换个入口又踩了一次。

    ★ 附带好处：路由这一层要的是"上一轮聊的是什么",这个信息**在用户那句问题里**就够了 ——
      助手答了什么，对"现在该用哪个工具"没有贡献，却正好是带偏它的东西。
    """
    lines = []
    for m in (history_msgs or [])[-turns * 2:]:
        role = m.get("role", "user")
        who = "用户" if role == "user" else "助手"
        lines.append(f"{who}：{str(m.get('content', ''))[:max_chars]}")
    if not lines:
        return ""
    # ★ 最后必须钉一句"别接着写上面那段"：模型的自回归惯性才是病根，
    #   光把它挪到 user 侧只是削弱，不是切断。
    return ("【之前的对话（仅供参考，用来理解指代）】\n" + "\n".join(lines) +
            "\n【以上是历史。现在只需要给**当前问题**挑一个工具，输出一行 JSON。】")


def _router_observation_block(obs, max_chars=OBS_MAX_CHARS, item_chars=OBS_ITEM_CHARS):
    """★ G1：把循环里已经取到的资料压成**一段摘要**，回灌给路由器问"够不够"。

    形状逐条抄 `_router_history_block`（理由见那个函数的长注释）：压成 **user 侧文本**、
    每条截断、末尾钉一句"别接着写上面那段" —— 自回归惯性才是病根，
    光把它挪到 user 侧只是削弱，不是切断。

    ★ 为什么这里【只放摘要、绝不放全文】：这一段的全部意义就是**别把 12k 塞进路由器**。
      正文（`o["text"]`，可能就是满预算的一整篇）是留给**最后那次生成**的；
      路由器要的是"我上一步查到了什么主题"，那是标题和前 200 字就够了的事。
      把全文喂进来 = 循环多花的这次路由调用直接变成一次更贵的调用，白做。

    ★ 末尾那段"下一步怎么办"是**这个循环唯一的终止信号出口** —— 用的是已有的
      `direct_answer`，不是新加一个 `finish` 动作（那会扰动 build_router_prompt
      和现有 18/18 路由断言）。语义靠这段话现场说清楚，工具表一个字都不用改。

    :param obs: [{"step", "tool", "args_json", "chunks", "text", ...}, ...]，按时间序
    :return: 字符串；obs 为空时返回 ""（★ 调用方据此决定**完全不插**这一段）
    """
    if not obs:
        return ""
    head = "【你在这次提问里已经做过的查询】"
    # ★ 尾段必须无条件留下（它是终止信号的说明书），所以先把它和头段的长度算进去，
    #   剩下的空间才给条目 —— 否则"资料一多就把出口说明挤没了"，
    #   模型看不见 direct_answer 那条路，只能一直查下去。
    tail = ("\n【以上只是摘要 —— 正文会在你决定开始回答之后一次性给你。】\n\n"
            "【现在决定下一步】\n"
            "- 还差关键的一环 → 再输出一行工具调用 JSON"
            "（换个关键词再查一次，或者用 read_document 点名叫某一篇）；\n"
            "- 需要把查到的数算出来 / 换算单位 → 输出 calculate 或 convert_units 那一行 JSON"
            "（算完还能继续查）；\n"
            "- 已经够回答了 → 输出 {\"tool\": \"direct_answer\", \"args\": {}}，"
            "表示停止查资料、开始作答。\n"
            "【只输出一行 JSON，别接着写上面的内容。】")
    # ★ G2：动作步（calculate / convert_units）**先渲染、单独渲染**。
    #   · 先渲染：它们是模型下一步推理的输入，被资料条目挤出 1200 字预算 = 等于没做过，
    #     模型会再算一遍（多花一步）。
    #   · 单独渲染：动作没有"资料"，照旧格式会写成「拿到 0 份资料」——
    #     模型看见 0 会以为算失败了。
    body, used = [], len(head) + len(tail)
    ordered = ([o for o in obs if o.get("kind") == "action"] +
               [o for o in obs if o.get("kind") != "action"])
    for o in ordered:
        if o.get("kind") == "action":
            # 剥掉那句给**生成**用的注解（"照抄不许重算"）—— 路由器要的是"算出来是什么"。
            # 换行同样压平：错误信息里带换行就能在提示词里伪造一个新段落（同资料那条）。
            flat = " ".join(str(o.get("text", "")).split())
            if flat.startswith("【工具"):
                flat = flat.split("】", 1)[-1].strip()
            lines = [f"- 第{o.get('step')}步 你调用了 {o.get('tool')}"
                     f"({o.get('args_json') or '{}'})，程序算出的结果是：{flat[:item_chars]}"]
        else:
            lines = [f"- 第{o.get('step')}步 你调用了 {o.get('tool')}"
                     f"({o.get('args_json') or '{}'})，拿到 {len(o.get('chunks') or [])} 份资料："]
            for g in (o.get("chunks") or []):
                # 压成一行：摘要里混进换行，就能在提示词里伪造出一个新段落（同 memory_context 那个口子）
                flat = " ".join(str(g.get("text", "")).split())
                lines.append(f"  · {g.get('title', '')}：{flat[:item_chars]}")
        block = "\n".join(lines)
        if used + len(block) > max_chars:
            if not body:                      # 一条都还没列 → 至少把第一次查询截短塞进去，
                room = max_chars - used       # 让模型知道"我查过"（否则它会把同一件事再查一遍）
                if room > 40:
                    body.append(block[:room] + "…")
            break                             # 装不下的整条不列 —— 头尾照留
        body.append(block)
        used += len(block)
    return head + "\n" + "\n".join(body) + tail


# ============================================================
#  深度思考（可选的第一次调用）—— 前端 index.html 上有个开关控制它
#    关：问题 + 历史 ────────────────────────→ 路由            （1 次调用）
#    开：问题 + 历史 →【先分析问题】→ 分析 + 问题 + 历史 → 路由（2 次调用）
#
#  为什么不塞进同一次调用里（让它先写 thought 再写 tool）也行？
#    行，而且更便宜。差别在于：两次调用时，第一次调用可以【完全不管格式】，
#    只要求它把问题想透；第二次调用拿到的是成文的分析，不用一边组织语言、
#    一边还惦记着"我得吐 JSON"。花一次 API 调用换"想的时候不用分心"，就这么个交易。
# ============================================================
# ------------------------------------------------------------
#  分析写多长？—— **两个数，必须一起改**
#    THINK_MAX_CHARS   写进提示词的【目标篇幅】。模型是照**这个数**写的。
#    THINK_MAX_TOKENS  【硬天花板】。提示词被无视时的兜底，正常永远碰不到。
#
#  ★ 只调 THINK_MAX_TOKENS 是没用的 —— 那是天花板不是目标。
#    2026-09-19 用户反馈"深度思考太短"就是这个原因：提示词里写着"200 字以内"，
#    而天花板 400 token 早就够写 400 字了 —— 卡住模型的从来是那句话，不是这个数。
#    反过来说："模型写得好短"这种问题，先去看提示词里那句字数限制，别急着调 token 上限。
#
#  云端没有词数焦虑（本地 1.5B 才需要省）：200 字 → 500 字。
#  天花板跟着抬到 1000：保守按"1 个汉字≈1 token"算也够写 1000 字，
#  是 500 字目标的 2 倍 —— 模型就算把"字数"当耳旁风也撞不到天花板。
#  ⚠️ 本地引擎照样吃这个值（chat() 的 max_new_tokens）。1.5B 上 1000 token 要跑一会儿，
#     切回本地时心里有数：这不是 bug，是"想让它多想"必然要付的时间。
# ------------------------------------------------------------
THINK_MAX_CHARS = 500         # 分析的目标篇幅（写进提示词；模型照这个数写）
THINK_MAX_TOKENS = 1000       # 分析篇幅上限（硬天花板，正常碰不到）


def build_think_prompt():
    """深度思考（第一次调用）的系统提示词。

    故意【不】要求 JSON：分析本来就是自由文本，硬套 JSON 只会多一个解析失败点，
    而解析失败的兜底恰恰就是"拿原文来用" —— 那不如一开始就要原文，最省事也最稳。
    """
    lines = [
        "你是分析助手。下面用户会提出一个问题，你先把这个问题想透，供之后的工具选择参考。",
        "",
        "本系统的知识库只收录海洋相关内容（海洋 / 海水 / 海洋生物 / 海洋地质 / 海洋环境 / 海洋工程）。",
        "",
        "只输出分析过程本身：不要回答问题、不要给出最终答案、不要输出 JSON、不要 markdown 标题。",
        "",
        "分析时请覆盖这几点：",
        "  1. 用户真正想问的是什么？（出现「它」「这个」这类指代，就结合上下文说明它指什么）",
        "  2. 属于什么领域？需要查知识库，还是凭常识就能直接答？",
        "  3. 如果要查知识库，检索关键词用哪几个词最准？（只列关键词，空格隔开）",
        "  4. 有没有需要拆成几步才能答清楚的地方？",
        "",
        # ★ 这个数字直接引用 THINK_MAX_CHARS：提示词写的字数和 token 天花板
        #   是两个数，写成两处字面量早晚会漂（改了这边忘了那边，模型就一直在
        #   一个已经不作数的旧篇幅里写）。写一次，两边都读它。
        f"篇幅 {THINK_MAX_CHARS} 字以内，直接开始写，不要写「好的」「分析如下」这种开场白。",
    ]
    return "\n".join(lines)


def think_question(user_query: str, history_msgs=None) -> str:
    """深度思考（第一次调用）：让模型先分析问题，返回那段分析文本。

    这里不解析、不校验格式 —— 模型写歪了也照样能当上下文用，最坏情况是"这次分析没用"，
    而不是"这次请求失败"。这正是"分析和决策拆成两次调用"最大的好处：
    第一次调用可以不管格式，专心让它想。
    """
    msgs = [{"role": "system", "content": build_think_prompt()}]
    msgs += _recent_turns(history_msgs)
    msgs.append({"role": "user", "content": user_query})
    # 分析不需要"稳定复现"，给点温度让它想得开（0.3：比路由活、比聊天稳）
    return chat_verbose(msgs, "深度思考",
                        temperature=0.3, max_tokens=THINK_MAX_TOKENS).strip()


def chat_verbose_stream(messages, tag, **kwargs):
    """chat_stream() 的日志版：边流边透传，流完了打一条和 chat_verbose 同样格式的日志。

    为什么要先攒齐再打，而不是收到一段打一段：
      · 分片是网络切的，一段可能只有半个词（"温" + "跃层"），一行行打出来没法读；
      · 更要命的是 GBK 控制台：一个 emoji 或生僻字被分片切成两半时，
        每一半都不是合法字符，逐段打印会抛 UnicodeEncodeError ——
        【正在流的那次请求会被自己的日志搞挂】。攒齐了过一遍 _console_safe 就没这问题。
      这也顺带保证了流式日志和非流式日志长得一模一样，好对照。
    """
    t0 = time.perf_counter()
    buf = []
    for delta in chat_stream(messages, **kwargs):
        buf.append(delta)
        yield delta
    print(f"\n===== [{tag}] {time.perf_counter() - t0:.1f}s =====")
    print(_console_safe("".join(buf)))


def think_question_stream(user_query, history_msgs=None):
    """深度思考的流式版：跟 think_question 用同一套提示词和参数，只是边生成边吐。

    做成生成器（yield 增量文本）而不是"边流边回调"，是为了让调用它的那个端点
    能用同一套写法把内容再转发给浏览器 —— 中间不需要任何状态。
    """
    msgs = [{"role": "system", "content": build_think_prompt()}]
    msgs += _recent_turns(history_msgs)
    msgs.append({"role": "user", "content": user_query})
    # 标签带"(流式)"，控制台里能一眼分出这次是流式那条路还是整页提交那条路
    yield from chat_verbose_stream(msgs, "深度思考(流式)",
                                   temperature=0.3, max_tokens=THINK_MAX_TOKENS)


def _decision(tool_name, args, raw, by_fallback):
    """把一次路由的结果打包成【决策记录】—— 日志、页面、以后的 agent 循环都读它这一份。

    为什么要 args_json 这个看着多余的字段：
      模板里写 {{ decision.args | tojson }} 的话，Jinja 那个过滤器默认把非 ASCII
      转义掉，页面上会变成 {"query": "\\u6e29\\u8dc3\\u5c42"} —— 一个中文问题看不懂。
      所以在 Python 这边用 ensure_ascii=False 先转好，模板只管显示。
    """
    return {
        "tool": tool_name,                                   # 最终选了哪个工具
        "args": args,                                        # 真正传给 run_tool 的参数字典
        "args_json": json.dumps(args, ensure_ascii=False),   # 同一份参数，给页面看
        "raw": raw,                                          # 模型原样吐出来的文本
        "by_fallback": by_fallback,                          # 是不是关键词规则兜底的
    }


def _guard_ask(decision, question, uid):
    """ask_user 的**限量守卫**：还有额度就原样放行，用完了就地降级成检索。

    返回一张（可能是新的）决策记录 —— 调用方拿到的永远是**最终**要执行的那张。

    ★ 为什么单独抽一个函数，而不是在两个端点里各写一遍 if：
      流式 /chat/stream 和整页 /chat **都要过这一关**，复制两份必然漂移
      （C1 那句老话）。而且这一关是**纯决策**（唯一碰状态的地方是 take_ask），
      单独摆出来，尺子能直接喂个假 store 把边界测干净，不用起服务。

    ★ 为什么降级成 search_knowledge 而不是 direct_answer：
      走到这一步说明用户这句话**确实缺信息**，但"缺信息"≠"没法查" ——
      检索至少能拿原话去撞一撞库（多跳题里那几问，多数能在资料里找到答案）。
      direct_answer 会拿这半截话去闲聊，那是**编**，比反问还糟（路线图 B 档原话）。
      ★ 用**用户原话**当查询词，不用 args 里那句反问 ——
      那句是"要念给用户听的"，拿去检索等于拿问句搜问句。
    """
    if decision["tool"] != TOOL_ASK:
        return decision
    if sessions.take_ask(uid, ASK_USER_PER_SESSION):
        return decision                 # 还有额度，放行
    # ★ 这是**设计好的天花板**，不是故障 —— 所以是 INFO 不是 log_degraded。
    #   记成降级的话，一个每段会话末尾都会正常发生的事会被报成"出问题了"，
    #   而 log_degraded 的价值全靠"它一响就是真出事"。
    applog.log_event(f"ask_user 额度已用完（本段会话最多 {ASK_USER_PER_SESSION} 次）"
                     f"→ 降级为 {TOOL_SEARCH}；问题={question!r}")
    return _decision(TOOL_SEARCH, {"query": question},
                     decision["raw"], decision["by_fallback"])


def route_tool(user_query: str, history_msgs=None, analysis: str = "",
               observations: str = ""):
    """决策：让模型填一张"工具调用单"，返回一张【决策记录】（形状见上面的 _decision）。

    tool 保证一定在 TOOLS 里、args 保证一定是 dict —— 调用方不用再做防御。
    raw / by_fallback 是留给【人看】的：页面上得把模型原样吐的东西摊开，
    而兜底那一支尤其要标出来 —— 要是不说，页面看着就像"模型选得很准"，
    实际是关键词规则替它选的。调试 agent 时最怕的就是这种"看起来在工作"。

    analysis：深度思考产出的那段分析（think_question 的返回值）。非空时塞进最后一条
    user 消息里 —— 模型是自回归的，只有写进上下文它才"看得见"，否则那段分析等于白算。

    observations（★ G1）：循环里**已经查到的资料的摘要**，第 2 步起才非空。
    ★ 它是**已经压好的字符串**、不是列表 —— 跟 analysis 同一个形状：这个函数是
      **无状态的纯决策体**（可重复调用，没有任何记忆），压不压、压多短是调用方的事
      （`_router_observation_block` 干这个）。让路由自己去读 obs 列表的话，
      它就得知道 chunks 的形状、还得知道预算多少 —— 那正是"循环本体没法单独测"的入口。
    ★ 空串时这一段**完全不出现**，于是第 1 步的 msgs 与 G1 之前逐字一致：
      现有路由断言（18/18 + 3/3 + 3/3）和 `_probe_route.py` 全部继续有效。
      这是不许动摇的不变式，尺子钉着它。
    """
    msgs = [{"role": "system", "content": build_router_prompt()}]
    # ★ 历史走 `_router_history_block`（压成一段 user 侧文本），**不**走 `_recent_turns`
    #   （真 assistant 消息）—— 理由和实测数据见那个函数的 docstring。
    hist = _router_history_block(history_msgs)
    if hist:
        msgs.append({"role": "user", "content": hist})
    # ★ G1：已查到的摘要放**历史之后、当前问题之前** —— 读起来是
    #   "之前聊了什么 → 这轮我已经查了什么 → 现在这个问题"。跟历史一样是 user 侧文本。
    if observations:
        msgs.append({"role": "user", "content": observations})
    if analysis:
        # 为什么不把分析伪装成一条 assistant 回复（那样更像"它在自言自语"）：
        # 装成 assistant，小模型容易顺着往下接着分析，而不去吐 JSON。
        # 放在 user 这一侧 = "别人递给我的一份资料"，让它照单办事的服从性明显更高。
        msgs.append({"role": "user", "content":
                     f"【对这个问题的前置分析】\n{analysis}\n\n"
                     f"【现在按上面的格式，只输出一行工具调用 JSON】\n用户问题：{user_query}"})
    else:
        msgs.append({"role": "user", "content": user_query})
    # 路由要的是"稳定复现"，所以温度=0（贪心）。
    # max_tokens 给 400 而不是 200：带上分析之后，模型偶尔会先复述两句再吐 JSON，
    # 200 会在 JSON 中途截断 → 解析失败 → 走关键词兜底，等于"加了思考反而变差"。
    raw = chat_verbose(msgs, "工具路由",
                       temperature=0.0, max_tokens=ROUTER_MAX_TOKENS)
    call = parse_model_json_output(raw)

    if isinstance(call, dict):
        name = call.get("tool")
        args = call.get("args") or {}
        if name in TOOLS and isinstance(args, dict):
            # 检索工具必须带 query；模型要是漏了，就拿用户原话当查询词
            if name == TOOL_SEARCH and not str(args.get("query", "")).strip():
                args["query"] = user_query
            return _decision(name, args, raw, by_fallback=False)

    # ---- 兜底：模型没吐出合法 JSON（小模型常见）→ 退回关键词规则猜一个 ----
    name = TOOL_SEARCH if any(h in user_query for h in OCEAN_HINTS) else TOOL_DIRECT
    # 模型原始输出已经由上面那条 [工具路由] 日志打全了，这里只标记"没解析成功"。
    # 注意：这行别放 emoji —— 中文 Windows 的 PowerShell 控制台是 GBK，
    # 打 emoji 会抛 UnicodeEncodeError，兜底日志自己把请求搞挂，比不兜底还糟。
    print(f"[route_tool] 路由失败 → 按关键词兜底为 {name}（原始输出见上面那条日志）")
    return _decision(name, {"query": user_query}, raw, by_fallback=True)


def _parse_answer(raw_output):
    """回答的收尾：把模型吐出来的东西变成"给用户看的正文"。

    ★ 2026-09-19 拆掉 JSON 信封之后，这里**只剩 strip**。

    为什么留着这个函数、而不在三个调用点直接写 `.strip()`：
      它是一道**将来会重新长回来的缝**。
        · `eval_generation.py` 是 import 它来收尾的（生成侧尺子必须跟线上同一个收尾口径，
          否则"尺子绿了但线上走的是另一套"——eval_context.py 当初改成 import 生产模块
          就是这个理由）；
        · 以后要给回答做任何后处理（去掉模型自带的 markdown 围栏、截掉"回答："前缀、
          过滤思考过程），加在这一处即可，三个调用点一行都不用动。

    原先它做的是：`parse_model_json_output(raw)` 取 `["answer"]`，取不到就返回
    `"解析失败：" + raw` 甩在页面上。现在那个失败模式**没有了** —— 模型直接吐正文，
    没有一层可以写歪的壳。（改动理由见 rag_prompt 里的注释。）
    """
    return (raw_output or "").strip()


def _clamp_top_k(value, default=8, low=1, high=20):
    """把模型给的 top_k 收进合法区间。

    模型给的可能是字符串（"8"）、小数、"8条"这种带字的、负数，甚至直接漏掉
    —— 不拦的话，一种结果是检索直接抛异常，另一种更隐蔽：它张嘴要 500 条，
    上下文被撑爆，超预算的裁剪逻辑再一通乱砍，最后答得更差。
    所以一律先转 int 再夹紧；转不动就用默认值（让它退回老行为，不是报错）。
    """
    try:
        n = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, n))


def _generate(msgs, tag, stream):
    """跑一次"生成回答"，逐条产出 ("delta", 增量文本)，最后一条是 ("done", 全文)。

    为什么抽出来：run_tool 的三条分支（检索 / 闲聊 / 纯函数工具）收尾都在做同一件事
    —— 要么一次性拿全文，要么边吐边攒。复制三遍的话，以后改一处必漏两处
    （C1 那句"两份实现必然漂移"）。

    stream=False 时**一条 delta 都不吐**，直接给 done：本地引擎的 chat_stream 是
    故意留的 NotImplementedError，老路必须走 chat()。所以"要不要流"是调用方
    （chat_stream_endpoint 依据 STREAM_OK）决定的，这里只管照做。
    """
    if not stream:
        yield ("done", chat_verbose(msgs, tag))
        return
    buf = []
    for d in chat_verbose_stream(msgs, tag):
        buf.append(d)
        yield ("delta", d)
    yield ("done", "".join(buf))


def run_tool(tool_name, args, user_query, history_msgs, analysis="", stream=False,
             memories="", profile="", gather_only=False):
    """第二跳：执行工具。【生成器】—— 边执行边吐事件，最后一个事件是 "done"（结果记录）。

    事件都是 dict，直接就能当 ndjson 的一行发给浏览器：

        {"type": "sources", "chunks": [...]}   检索到了资料（生成之前就发，用户先看到来源）
        {"type": "delta",   "text": "..."}      回答的增量文本
        {"type": "done", "chunks", "answer", "tool_result", "retrieval_path"}

    ★ G1 `gather_only=True`：**只取数、不生成**，吐一条
      `{"type": "observation", "tool", "chunks", "text", "retrieval_path"}` 就返回。
      给 agent 循环用 —— 循环要的是"这一步查到了什么"，生成留给最后一步统一做。
      · 只有 `search_knowledge` / `read_document` 认这个开关（也就是 `GATHER_TOOLS`）；
        其余工具（闲聊/计算/换算/目录/反问）**本来就不取数**，循环根本不会带着它进来。
      · 短路点一律摆在**取数做完之后、生成开始之前** —— 取数逻辑一份实现，
        跟 `gather_only=False` 那条路共用（C1 那句老话：两份实现必然漂移）。
      · **不**发 `sources`：循环在最后统一发一次，内容是合并裁剪后的真·引用清单。
        中途各发一次的话，页面上会攒出一串"第 1 步的资料 + 第 2 步的资料"，
        而模型最终看到的其实是合并去重后的另一份 —— 显示的跟用的对不上。

    ★ 2026-09-19 为什么改成生成器：网页端要"边生成边显示"，而这里唯一能吐增量的
      就是模型生成那一段。要是另写一个 run_tool_stream，"检索那条路"就会有两份实现
      —— C1 已经买过这个教训（两份实现必然漂移）。所以只留一份实现：
        · 网页流式那条路直接 for 这个生成器；
        · 不流式的（老 /chat、本地引擎）用下面的 run_tool_sync() 把它抽干，只要最后那张记录。
      `stream=True` 才走 chat_stream；引擎支不支持由调用方先看 STREAM_OK（见端点注释）。

    结果记录的字段（"done" 那份）：
        {"chunks": [...], "answer": "...", "tool_result": "工具原样返回的东西",
         "retrieval_path": "rerank" | "rrf_fallback" | ""}

    retrieval_path 是 C3 加的：**只有**走检索那条路才填，其余工具（闲聊 / 计算 / 换算 /
    精读 read_document / 目录 list_topics / 反问 ask_user）一律空串 —— 字段名说的就是"这轮走没走检索"，
    工具名归 log_turn 的 "tool" 字段管，不让这一个字段兼职两件事。
    它一路流到 log_turn，于是"这一轮到底走没走精排"变成可查的 —— 在此之前，
    rerank 悄悄降级成 RRF，日志里一个字都没有。

    为什么用字典而不是元组：工具变多以后，每种工具的产物不一定一样
    （检索有 chunks、计算有结果文本、以后可能有图表），元组会一路长成
    (chunks, answer, tool_result, x, y)。字典加字段不影响老代码。

    这就是"派发表"。注意最后生成回答时用的是 user_query（用户原话），
    而 args["query"] 只管检索 —— 这正好是以后做 B3 query 改写要插进来的位置。

    analysis（深度思考的产出）一路透传给 rag_prompt：它是"该回答什么"的判断依据，
    不是知识来源 —— 这条边界由引擎里的 _intent_block 在提示词里划清楚。
    闲聊那条路【不】传：追问指代在检索路上是真问题，闲聊里收益很小，而本地小模型
    对 system 里塞东西的 JSON 服从性本来就脆，不值得为这点收益去冒险。
    ⚠️ analysis 那条"闲聊不传"的取舍**不适用于 memories**（E3）：
    记忆最值钱的那条（「我显卡只有 4GB」）落到"推荐个本地模型"上时，路由多半选 direct_answer ——
    闲聊那条路不注入，E3 就等于只做了一半。所以 memories 三条路都传。

    ★ memories / profile 为什么都是**字符串参数**，而不是让这里自己去取：
      这个函数是**纯派发器**（收 (name, args) + 上下文，不碰库、不认 uid）——
      它一旦自己去读记忆，就同时具备了"知道是谁"和"自己去查"两件事，
      以后做 agent 循环（G）时这一段就没法单独测了。
      uid 只有端点知道，所以"召回/读画像"在端点上做，这里只负责**把结果送到该去的地方**。

    ★ F 的 profile 跟 memories **三条路都传**，理由同 memories（见上）：
      画像每轮都该生效，而路由选哪条工具是它自己的事 —— 让"闲聊那条路没有画像"
      等于让画像的效果取决于路由的脾气。位置在 system 里比记忆更靠前（见引擎里的拼装顺序）。
    """
    if tool_name == TOOL_SEARCH:
        top_k = _clamp_top_k(args.get("top_k"))
        retrieved_chunks, context_text, retrieval_path = rag_pipeline(
            args.get("query") or user_query, top_k=top_k)
        # ★ G1 短路：只取数、不生成（理由见函数 docstring）。
        #   ★ 空列表也照发 —— 跟下面那个 `if retrieved_chunks` 的规矩**故意不一样**：
        #     循环要靠 `len(chunks) == 0` 判断"这一步什么都没捞到"，
        #     而那种情况再查下去也是白查，该收手去生成。
        if gather_only:
            yield {"type": "observation", "tool": tool_name,
                   "chunks": retrieved_chunks,
                   "text": context_text,     # 模型本来会看到的那段（回灌路由器时会被压成摘要）
                   "retrieval_path": retrieval_path}
            return
        # 资料**先于**回答发出去：用户在等回答的时候就能看见"检索到了什么"，
        # 而这一段不花额外时间 —— 检索本来就跑完了，白等白不发。
        # 空列表时不发（跟整页渲染那边 `{% if chunks %}` 的行为一致：没卡片）。
        if retrieved_chunks:
            yield {"type": "sources", "chunks": retrieved_chunks}
        # 带上历史和深度思考的分析：以前这里两样都没传，于是"路由看得懂追问、
        # 生成回答却看不懂"，追问"那它的深度呢"必然答偏。
        msgs = rag_prompt(user_query, context_text, history_msgs, analysis, memories, profile)
        for kind, val in _generate(msgs, "生成回答(检索)", stream):
            if kind == "delta":
                yield {"type": "delta", "text": val}
            else:
                yield {"type": "done", "chunks": retrieved_chunks,
                       "answer": _parse_answer(val), "tool_result": "",
                       "retrieval_path": retrieval_path}
        return

    if tool_name == TOOL_READ:
        # 跟检索并列的"查库"工具，产出却是**一整篇**。照样先发 sources ——
        # 用户能看见 agent 到底把哪篇读全了，而这一段不花额外时间（库已经查完了）。
        # 取数三步全在 OREantest.read_document 里（找标题 → 捞全篇 → 拼段），
        # 这里只负责"发事件 + 渲染成给模型的文本"。
        doc, note = read_document(client, args.get("title") or "", collection_name)
        if doc is None:
            # 读不到也**走生成**：让模型用已有知识兜一句，同时把原因如实讲出来。
            # note 是模型唯一的纠正依据，所以它必须是完整的人话（同 PURE_TOOLS 那些报错）。
            tool_ctx = f"【工具 {TOOL_READ} 没读到东西】{note}"
        else:
            tool_ctx = render_document_tool(doc)
        # ★ G1 短路：sources 挪到短路**之后**发（循环只在最后统一发一次）。
        #   gather_only=False 时对外的事件顺序与 G1 之前**完全一样**：还是"先 sources、再生成"
        #   —— 这里只是把赋值和 yield 换了个先后，而 `render_document_tool` 没有副作用。
        if gather_only:
            yield {"type": "observation", "tool": tool_name,
                   "chunks": [doc] if doc else [], "text": tool_ctx,
                   "retrieval_path": ""}   # 精读**压根没走检索**（同下面那条 done 的规矩）
            return
        if doc is not None:
            yield {"type": "sources", "chunks": [doc]}
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile)
        for kind, val in _generate(msgs, "生成回答(精读)", stream):
            if kind == "delta":
                yield {"type": "delta", "text": val}
            else:
                # tool_result 只有失败时非空：成功时整篇正文已经在 chunks 里，
                # 再抄一份进日志只是让它变胖（同"检索类工具为空"那条规矩）。
                # ★ retrieval_path 留空 —— 这一轮**压根没走检索**，字段名说的就是这件事；
                #   工具名已经在 log_turn 的 "tool" 字段里，不用让这个字段兼职。
                yield {"type": "done", "chunks": [doc] if doc else [],
                       "answer": _parse_answer(val), "tool_result": note,
                       "retrieval_path": ""}
        return

    if tool_name == TOOL_TOPICS:
        # 跟检索/精读并列的"查库"工具，但这次的产物**不是资料，是一张目录** ——
        # 所以不发 sources 事件：一张方向清单冒充不了资料卡片，硬发只会让前端
        # 显示一行没有正文、没有分数、也没有「出自问题」的怪卡片。
        topics, note = list_topics()
        if topics is None:
            # 读不到也**走生成**：让模型如实说"我拿不到目录"，而不是装作列了一遍。
            # note 是模型唯一的纠正依据（同 read_document 那条规矩）。
            tool_ctx = f"【工具 {TOOL_TOPICS} 没读到底目录】{note}"
        else:
            tool_ctx = render_topics_tool(topics)
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile)
        for kind, val in _generate(msgs, "生成回答(目录)", stream):
            if kind == "delta":
                yield {"type": "delta", "text": val}
            else:
                # tool_result 成功时为空（同 read_document）：目录是**静态文件**里读出来的，
                # 整份抄进 turns.jsonl 只是让它每行胖 2000 字，而且**零信息** ——
                # 想核对随时能重新读 data/kb_topics.json。失败时 note 非空，那才有信息。
                yield {"type": "done", "chunks": [], "answer": _parse_answer(val),
                       "tool_result": note, "retrieval_path": ""}
        return

    if tool_name == TOOL_ASK:
        # ★ 这条路**不调模型**（全项目唯一一条）：反问的那句话已经由路由器写好了 ——
        #   而路由器是唯一同时看得见"用户原话 + 历史"的地方，所以它才是该写这句的人。
        #   再过一遍生成，等于给一句已经写好的反问套一层可能写歪的壳，还白花一次调用。
        #
        # ★ 下面那条 delta 是**手动**发的，不是从 _generate 里来的 —— 别删它：
        #   流式前端只有收 delta 才把字写进答案卡（done 只拿 finalAnswer 去存记忆，
        #   见 index.html）。少了它，用户在页面上看见的是一张**空白的答案卡**。
        #   这是"工具不生成回答"这条路和别的工具唯一不一样的地方。
        message = str(args.get("message") or "").strip()
        if not message:
            # 模型选了工具却没填 message（1.5B 干得出来）。给一句通用反问兜住，
            # 而不是把空字符串当回答发出去 —— 空白气泡比一句笨拙的追问糟得多。
            message = "你说的是哪个？我这儿有个指代没对上，怕答错了。"
        yield {"type": "delta", "text": message}
        # chunks 空（没检索）、retrieval_path 空（这一轮压根没查库）、
        # tool_result 空（message 已经原样进 answer 了，再抄一份进日志只是让它变胖）。
        yield {"type": "done", "chunks": [], "answer": _parse_answer(message),
               "tool_result": "", "retrieval_path": ""}
        return

    if tool_name == TOOL_DIRECT:
        # E3：闲聊这条路也带记忆（理由见 run_tool 的 docstring）。F 的画像同理。
        msgs = chat_prompt(user_query, history_msgs, memories, profile)
        for kind, val in _generate(msgs, "生成回答(闲聊)", stream):
            if kind == "delta":
                yield {"type": "delta", "text": val}
            else:
                yield {"type": "done", "chunks": [], "answer": _parse_answer(val),
                       "tool_result": "", "retrieval_path": ""}
        return

    if tool_name in PURE_TOOLS:
        # 执行。工具自己抛的错（单位不认识、式子写歪了）原样带给模型看 ——
        # 这就是模型唯一的纠正依据，所以错误信息必须写全（见 agent_tools 里那些报错）。
        try:
            result_text = PURE_TOOLS[tool_name](**args)
        except TypeError as e:
            # 参数名写错 / 少给了参数。把正确的形状摆给它看，比只说"错了"有用。
            result_text = (f"工具没执行成功：参数得写成 {TOOLS[tool_name]['args']}"
                           f"（错误：{e}）")
        except ValueError as e:
            result_text = f"工具没执行成功：{e}"
        print(f"[run_tool] {tool_name} → {_console_safe(result_text)}")
        # 工具结果照样过一遍生成 —— 用跟检索完全一样的 rag_prompt。
        # 之所以不直接把工具结果当回答返回：这样"加工具"永远只有一种形状
        #（工具产出 → 模型组织成回答），不会每种工具一套流程。
        # 而"工具返回"对模型来说就是"参考资料"，反幻觉那套规则正好复用。
        # 那句话是关键：模型看到 20 节 = 37.04 km/h 会很热心地"帮忙验算"一遍，
        # 然后拿自己算错的数把工具给的（对的）覆盖掉 —— 必须按死。
        tool_ctx = (f"【工具 {tool_name} 返回。这是程序算出来的准确结果："
                    f"照抄它的数字，不许自己重算，也不许改动】\n{result_text}")
        if gather_only:
            # ★ G2：只执行、不生成 —— 循环要的是"这一步算出了什么数"。
            #   注解（照抄不许重算）**必须**留在 text 里跟着走到最终生成，
            #   那是 PURE_TOOLS 这条设计的全部意义。
            #   `result` 是不带注解的原始结果，给 `done["tool_result"]` 留痕用
            #   （跟单步时代 `tool_result=result_text` 同一个口径）。
            yield {"type": "observation", "tool": tool_name, "chunks": [],
                   "text": tool_ctx, "result": result_text, "retrieval_path": ""}
            return
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile)
        for kind, val in _generate(msgs, "生成回答(工具)", stream):
            if kind == "delta":
                yield {"type": "delta", "text": val}
            else:
                yield {"type": "done", "chunks": [], "answer": _parse_answer(val),
                       "tool_result": result_text, "retrieval_path": ""}
        return

    raise ValueError(f"没有这个工具：{tool_name}")


def run_tool_sync(*args, **kwargs):
    """把 run_tool 这个生成器抽干，只要最后那张结果记录。

    ★ G1 之后两条端点都改走 agent_loop 了，所以它现在的身份是：
      ① `test_agent_plumbing.py` 第 6 节驱动 run_tool 的**测试夹具**；
      ② "老路"行为的参照实现 —— 循环里的 `_passthrough` 要跟它写出**同一个形状**。
      留着它，是因为"抽干生成器取最后一条"这个动作本身仍然是对的，
      而且删掉就等于把上面那两条用途一起删了。
    """
    kwargs.pop("stream", None)        # 抽干时流式没有意义，一律走一次性生成
    record = None
    for ev in run_tool(*args, **kwargs):
        if ev["type"] == "done":
            # 把 "type" 摘掉：结果记录对调用方的契约是**四个字段**
            #（chunks / answer / tool_result / retrieval_path），
            # 那是 log_turn 和模板都在查的东西。事件层多出来的那个键不该漏出去。
            record = {k: v for k, v in ev.items() if k != "type"}
    return record


def _merge_observations(obs, budget):
    """★ G1：把循环里 N 步取到的资料拼成**一段**参考资料。纯函数，返回 (context, groups)。

    · **同 title 去重**：两步都捞到同一篇 → 只留一份。语料里 title 存的就是原问题文本
      （context_builder 那句注释），同 title 就是同一份资料，重复摆两份只是白占预算。
    · ★ **新的在前** —— 第 2 步是模型看过第 1 步之后才决定要的，更贴近它当时缺的那一块；
      预算不够时先保它。
      ⚠️ 这是一个**没实测过的旋钮**：没有数据说它比"旧的优先"好。先定死是为了让行为可复现，
      等 G3 的 eval_agent.py 出数再调 —— 别在尺子出数之前把它当"已经验证过的选择"。
    · 裁剪直接复用 `context_builder.trim_by_blocks`（**按整块裁**，不是按字符截）——
      那是 C1-d 实测买来的：字符截会让 25 题里 9 题交半截，半句话被当成一份完整资料喂下去。
      渲染用 `render_context`，于是编号从 1 连续排下来，两步之间不会冒出两个"资料1"。

    为什么不把两步的原始 hits 合起来重走一遍 `build_context`：那要改 `rag_pipeline` 的
    返回值（它现在吐的是**已经拼好的组**，没有 id/source，喂不回 merge_siblings），
    而那个 3 元组是 C3 钉过的契约（eval_generation.retrieve 也照它写）。这里只用两个
    现成纯函数，检索层一个字节都不动。
    """
    groups, seen = [], set()
    for o in reversed(obs):                       # 新的一步先占位
        for g in (o.get("chunks") or []):
            t = g.get("title", "")
            if t in seen:
                continue
            seen.add(t)
            groups.append(g)
    kept, _ = trim_by_blocks(groups, budget)
    return render_context(kept), kept


def _render_action_block(acts, max_chars=500):
    """★ G2：把循环里**执行过的动作**（calculate / convert_units）拼成一段，放在资料**前面**。

    ★ 为什么必须放前面：模型读上下文是从头读的。算好的数落在 12k 资料之后，
      跟没给差不多（MH04 那条实测：一次塞 12 块，第 9~12 块基本被无视）。

    ★ 为什么用 `a["text"]` 而不是 `a["result"]`：text 里带着
      「这是程序算出来的准确结果：照抄，不许自己重算」那句注解 —— 少了它，
      模型会热心地"帮忙验算"一遍，然后拿自己算错的数把工具给的（对的）覆盖掉。
      （同 `run_tool` 里 PURE_TOOLS 分支那句话的理由，见那里的长注释。）
    """
    if not acts:
        return ""
    lines = ["【本轮你已经调用程序算出来的结果 —— 直接照抄，不许自己重算】"]
    for a in acts:
        lines.append(str(a.get("text", ""))[:max_chars])
    return "\n".join(lines)


def agent_loop(user_query, history_msgs, analysis="", memories="", profile="",
               stream=False, guard=None, steps=None):
    """★ G1 循环本体。【生成器】

    事件形状跟 run_tool 一脉相承，多两种：

        {"type": "route", "step", "decision", "seconds"}   一步一张工具卡（端点渲染成 HTML）
        {"type": "observation", "step", "n", "seconds"}    ★ 循环**内部**事件，端点不转发
        sources / delta / timings / done                   同 run_tool

    `done` 比 run_tool 那份多带三个字段（`steps` / `decision` / `timings`），给 log_turn 用。
    `decision` 是**第一步**那张 —— 跟 log_turn 的老字段（tool/args/by_fallback/router_raw）
    对齐，也就是"这一轮到底选了什么工具"；全过程在 `steps` 里，一步不少。

    控制流：**路由 → (取数 → 再路由)* → 生成一次**。

    ★ 为什么最后只生成**一次**（而不是每步各生成一段再拼）：
      循环的卖点是**聚焦**，不是"多跳"。实测摆着两条：多跳净值 ≈ +3 个百分点，
      而"单纯多喂 4 块上下文"值 +11；MH04 更直接 —— gold 明明在上下文里，
      一次塞 12 块时第 9~12 块基本被无视。所以要让**最后一次生成**面对一份
      小得多、干净得多的上下文：两次搜索的结果合并去重 + 一次按块裁剪，
      而不是把两批资料各生成一遍再缝起来（那只会缝出两份语气不同的答案）。
      附带好处：全程只有一个答案卡，前端零改动。

    六个终止条件（前四个是路线图 G1 定的）：
      ① 模型选了 `LOOP_TOOLS`（= 取数 + 动作）之外的任何工具 —— 对已经取过数的循环来说，
         这**就是**"够了"这个信号（出口写在 `_router_observation_block` 末尾）。
         ★ 复用 `direct_answer` 而不新增一个 `finish` 动作：加动作要动 TOOLS +
           build_router_prompt，现有那 18/18 路由断言就得重跑一遍。
         ★ 但**第 1 步**选这些工具时不能这么解释 —— 那是正常的闲聊/换算/目录/反问，
           必须原样跑完（见 `_passthrough`）。
         ★★ G2（2026-10-18）：判据从"不取数"改成"执行完不能继续"。`calculate` /
            `convert_units` 属于**动作**（`ACTION_TOOLS`），执行完还能继续查、继续算。
            G2 之前它们被当成"够了"，于是第 2 步的计算**根本没执行**。
      ② 步数到 `MAX_STEPS`（取数）/ `MAX_ACTION_STEPS`（动作）—— **两本账分开记**，
         动作步不占取数步数（用户 2026-10-18 拍板）。
         ★ 总轮次另有硬上限 `MAX_STEPS + MAX_ACTION_STEPS`：这是"不会无限转"的结构保证，
           不靠每加一条 `continue` 都记得去加计数器。
      ③ 与前面某一步"工具 + 参数"完全相同 → 收手（★ 这条必须有尺子证明它真触发过，
         否则它就是个装饰品 —— 路线图 G3 点名要的）
      ④ 累积的资料已经吃满 `RAG_CONTEXT_BUDGET` → 再查也放不进去
      ⑤ 本步路由是**关键词兜底**的（`by_fallback=True`）：模型这次没吐出合法 JSON，
         别再花钱问第二次
      ⑥ 本步取数抛异常、或者一块都没拿到 → 当作这一步没取到，直接去生成
         （★ 异常**不许吞**：留一条 log_degraded。症状是"循环怎么少了一步"，
            跟"循环本来就是一步"长得一模一样，不留痕就查不出来）

    :param guard: 端点的 `_guard_ask` 包一层传进来（ask_user 限量守卫）。
                  ★ 做成回调而不是在这里直接调，是为了让循环保持"不认 uid、不碰 store"——
                  `run_tool` 的 docstring 讲过同一个理由：那样这一段才能单独测。
    """
    # ★ `steps` 允许**由调用方传进来**（一个空列表），循环就地往里记。
    #   为什么非要这样：循环是个生成器，它在第 2 步炸掉时，端点根本拿不到 `done`
    #   ——"路由卡早就发到浏览器上了，日志里却记着 tool=None"（C3 那条老规矩：
    #   **卡已经发出去了，日志不能装作没发生过**）。把列表交给调用方持有，
    #   炸到哪一步就记到哪一步，而且**只有一份实现**（两处各记一遍必然漂移）。
    if steps is None:
        steps = []
    # ★ G2：两本账分开记。
    #   `obs`  = 取到的**资料**（进最终上下文、进 sources、进预算核算）
    #   `acts` = 执行过的**动作结果**（进最终上下文，但**不进** sources —— 它不是资料）
    #   `opts` = 两者按时间序合一，只喂给路由器（否则路由器看不见"我算过什么"，
    #            会以为那一步失败了、再算一遍）
    obs, acts, opts, seen = [], [], [], set()
    first_decision = None
    decision = None
    timings = {}
    max_steps = MAX_STEPS if AGENT_LOOP else 1
    # ★ 总轮次硬上限：**这一条才是"不会无限转"的保证**。
    #   G1 用的是 `for range(max_steps)`，天然有界；G2 要分两种步数，
    #   如果换成 `while` + 两条 `continue`，一个不断换算式子的模型就能一直转下去
    #   （每轮一次付费路由调用）。所以仍然用 `for`，只是把轮次上限设成两种步数之和，
    #   再在体内按种类分别封顶 —— 结构上有界，不靠"记得加计数器"。
    max_actions = MAX_ACTION_STEPS if AGENT_LOOP else 0
    max_rounds = 1 if not AGENT_LOOP else (MAX_STEPS + MAX_ACTION_STEPS)
    n_gather = n_action = 0
    # 收手原因。★ 没有它，"模型说了够了"和"步数被掐断"在日志里长得一模一样 ——
    #   那就没法回答"MAX_STEPS 该不该调"这个问题（mall 那边有 finished 标志，我们之前没有）。
    exit_reason = "single" if not AGENT_LOOP else "max_rounds"

    def _passthrough(d):
        """第 1 步就选了个**自己会出答案**的工具 → 跟 G1 之前**逐字等价**地跑完这一轮。

        包含两种：① `direct_answer`/`ask_user`/`list_topics`（不在 `LOOP_TOOLS` 里）；
        ② `calculate`/`convert_units` 但**手上还没有资料**（用户就是在问一个纯计算，
        不需要检索）。用户 2026-10-18 拍板：这一支保持现状，不在循环里先算再生成。

        ★ 为什么必须原样透传、而不是在循环里另写一套：这些工具的后半段各有各的讲究 ——
          `ask_user` 那条**手动发的 delta**（少了它用户看见的是一张空白答案卡）、
          `list_topics` 刻意不发 sources、`PURE_TOOLS` 那段"照抄数字不许自己重算"的措辞。
          复制一份必然漂移（C1 那句老话：两份实现迟早对不上）。
        """
        # ★ "透传"要跟"模型查够了"分开记：前者是**第 1 步就没打算查**（闲聊/算数/反问），
        #   后者是查过之后收手。混成一个值，`exit` 就没法用来判断步数够不够。
        if steps:
            steps[-1]["kind"] = "passthrough"
            steps[-1]["exit"] = "passthrough"
        for ev in run_tool(d["tool"], d["args"], user_query, history_msgs, analysis,
                           stream=stream, memories=memories, profile=profile):
            if ev["type"] == "done":
                # 补上循环的留痕字段，形状跟循环自己生成的那条 done 保持一致
                yield {**ev, "steps": steps, "decision": d, "timings": dict(timings),
                       "exit": "passthrough"}
            else:
                yield ev

    for i in range(1, max_rounds + 1):
        # ---- 路由。第 1 步 observations="" → 提示词与 G1 之前逐字一致 ----
        _t = time.perf_counter()
        decision = route_tool(user_query, history_msgs, analysis,
                              observations=_router_observation_block(opts))
        dt_route = time.perf_counter() - _t
        # 键名沿用单步时代的"工具路由"，语义也仍然是"路由一共花了多少"——
        # 多步时是累加。每张卡上显示的是**自己那一步**的耗时（route 事件里的 seconds）。
        timings["工具路由"] = timings.get("工具路由", 0.0) + dt_route
        if guard is not None:
            decision = guard(decision)     # ask_user 限量守卫：判+扣在 store 的锁里原子做完
        if first_decision is None:
            first_decision = decision
        tool_name, tool_args = decision["tool"], decision["args"]
        steps.append({"step": i, "tool": tool_name,
                      "kind": "",                  # gather / action / stop / fallback / repeat / passthrough
                      "args_json": decision["args_json"],
                      "by_fallback": decision["by_fallback"],
                      "router_raw": decision["raw"],
                      "retrieval_path": "", "n_chunks": 0,
                      "seconds": round(dt_route, 2)})
        yield {"type": "route", "step": i, "decision": decision, "seconds": dt_route}

        # ---- ① 模型选了"执行完不能继续"的工具 = 终止信号 ----
        #   ★ G2 改的是判据：以前是「不在 GATHER_TOOLS 里」，那会把 calculate 也当成
        #     "够了"（计算根本没执行，日志里却记着一行 calculate）。
        #     现在是「不在 LOOP_TOOLS 里」—— calculate/convert_units 属于动作，能继续。
        if tool_name not in LOOP_TOOLS:
            if not opts:                   # 第 1 步就这样 → 是正常的闲聊/反问/目录，不是"够了"
                yield from _passthrough(decision)
                return
            steps[-1]["kind"] = "stop"
            exit_reason = "model_stop"
            break                          # 已经有料了 + 模型不再查 → 去生成
        # ---- ⑤ 路由兜底：模型这次没吐出合法 JSON，别再问第二次 ----
        if decision["by_fallback"]:
            applog.log_event(f"agent 循环：第 {i} 步是关键词兜底（模型没吐出合法 JSON），"
                             f"不再进入下一步；工具={tool_name}")
            if not opts:
                yield from _passthrough(decision)
                return
            steps[-1]["kind"] = "fallback"
            exit_reason = "fallback"
            break
        # ---- ③ 重复动作 ----
        key = (tool_name, decision["args_json"])
        if key in seen:
            # ★ INFO 不是 log_degraded：这是**设计好的天花板**，不是故障
            #   （同 ask_user 额度用完那条）。报成降级 = 假警报，
            #   而 log_degraded 的价值全靠"它一响就是真出事"。
            applog.log_event(f"agent 循环：第 {i} 步与前面某一步动作完全相同"
                             f"（{tool_name} {decision['args_json']}），提前收手去生成")
            steps[-1]["kind"] = "repeat"
            exit_reason = "repeat"
            break
        seen.add(key)

        # ---- ② 分账：动作步 / 取数步各自封顶（★ 动作不占取数步数）----
        if tool_name in ACTION_TOOLS:
            # ★ 还没取到任何东西 → 用户就是让算个数，不需要资料。
            #   原样透传（用户 2026-10-18 拍板），也保住了 AGENT_LOOP=False 那条不变式。
            if not opts:
                yield from _passthrough(decision)
                return
            if n_action >= max_actions:
                steps[-1]["kind"] = "stop"
                exit_reason = "max_action"
                break
        else:
            if n_gather >= max_steps:
                steps[-1]["kind"] = "stop"
                exit_reason = "max_steps"
                break

        # ---- 执行（取数 / 动作，这一步都**不生成**）----
        _t = time.perf_counter()
        new = None
        try:
            for ev in run_tool(tool_name, tool_args, user_query, history_msgs, analysis,
                               stream=False, memories=memories, profile=profile,
                               gather_only=True):
                if ev["type"] == "observation":
                    new = ev
        except Exception as e:
            # ---- ⑥ 中途错误不许吞（路线图 G1 原话）----
            #   ★ 「不许吞」= 必须留痕（log_degraded）**且**不许静默改变语义。
            #   ⚠️ 所以第 1 步的失败在这里**照样往外抛**：那是"检索/精读整个炸了"，
            #     跟 G1 之前 run_tool 直接抛到端点是**同一个故障**，用户该看见那张
            #     😵 卡片，而不是一个拿闲聊 prompt 编出来的答案。这是不变式的一部分。
            #     循环能自己扛的只有"第 2 步以后失败"—— 那时手上有料，
            #     降级成"用第 1 步的资料答"是有意义的降级。
            applog.log_degraded(f"agent 循环第 {i} 步执行失败（工具={tool_name}）"
                                + ("→ 第一步就失败，抛给端点" if not opts else
                                   "→ 已有资料，当作这一步没取到，去生成"), repr(e))
            if not opts:
                raise
        dt_exec = time.perf_counter() - _t

        # ---- 动作工具：结果进 `acts`，然后**继续**（不占取数步数）----
        if tool_name in ACTION_TOOLS:
            n_action += 1
            steps[-1]["kind"] = "action"
            if not new:
                # 动作没吐出 observation（不该发生；工具自己的参数错在 run_tool 里已经被
                # 变成一段错误文本了，那是正常 observation）。留痕后收手，不空转。
                applog.log_event(f"agent 循环第 {i} 步动作没返回结果（{tool_name}），收手去生成")
                exit_reason = "empty"
                break
            new["step"], new["args_json"] = i, decision["args_json"]
            new["kind"] = "action"
            acts.append(new)
            opts.append(new)
            yield {"type": "observation", "step": i, "n": 0, "seconds": dt_exec}
            continue

        # ---- 取数工具 ----
        n_gather += 1
        steps[-1]["kind"] = "gather"
        if not new or not new.get("chunks"):
            # 一块都没拿到 → 再查也是白查。不进 obs（免得把"空手而归"当成一步成果记进日志）
            applog.log_event(f"agent 循环第 {i} 步没取到资料（{tool_name}），收手去生成")
            exit_reason = "empty"
            break
        # ★ 回灌路由器时要显示"第几步、用的什么参数" —— 这两个字段是 `_router_observation_block`
        #   拼摘要时按名字取的。少一个就渲染成 `第None步`（尺子当场抓到过一次），
        #   而且**不报错**：摘要照样拼出来、模型照样读，只是每一步看起来都叫 None。
        new["step"], new["args_json"] = i, decision["args_json"]
        new["kind"] = "gather"
        obs.append(new)
        opts.append(new)
        steps[-1]["retrieval_path"] = new.get("retrieval_path") or ""
        steps[-1]["n_chunks"] = len(new["chunks"])
        yield {"type": "observation", "step": i, "n": len(new["chunks"]),
               "seconds": dt_exec}
        # ---- ④ 累积的观测已经吃满上下文预算 ----
        if sum(len(c.get("text", "")) for o in obs for c in o["chunks"]) >= RAG_CONTEXT_BUDGET:
            applog.log_event(f"agent 循环：累积资料已吃满上下文预算"
                             f"（{RAG_CONTEXT_BUDGET} 字符），第 {i} 步后收手")
            exit_reason = "budget"
            break

    # ---- 生成：全程只有这一次 ----
    if obs or acts:
        # ★ 动作结果放在**资料前面**：模型从头读，算好的数落在 12k 后面等于没给。
        action_block = _render_action_block(acts)
        # 预算扣掉动作那段（封底 2000：别让动作文本把资料挤光）
        budget = max(RAG_CONTEXT_BUDGET - len(action_block), 2000)
        context, chunks = _merge_observations(obs, budget)
        if action_block:
            context = (action_block + "\n\n" + context) if context else action_block
        yield {"type": "sources", "chunks": chunks}
        msgs = rag_prompt(user_query, context, history_msgs, analysis, memories, profile)
    else:
        # 走到这儿只有一种可能：有一步取数失败了/空手而归，且之前也没取到东西。
        # 那就当闲聊答（跟 G1 之前 direct_answer 那条路同一个形状）——
        # 别硬塞一段空参考资料进 rag_prompt，那会让模型对着"资料："后面的一片空白编。
        chunks = []
        msgs = chat_prompt(user_query, history_msgs, memories, profile)
    # ★ 收手原因写进最后一步（`steps` 本来就整条落进 turns.jsonl，端点不用改）
    #   和 `done`（给尺子读）。没有它，"模型说够了"和"步数被掐断"分不开。
    if steps:
        steps[-1]["exit"] = exit_reason
    for kind, val in _generate(msgs, "生成回答(agent)", stream):
        if kind == "delta":
            yield {"type": "delta", "text": val}
        else:
            yield {"type": "timings", "timings": dict(timings)}
            yield {"type": "done", "chunks": chunks, "answer": _parse_answer(val),
                   # ★ 有动作步时把**最后一个工具的真实返回**带出去（跟单步时代
                   #   `tool_result=result_text` 同一个口径）。G2 之前这里恒为 ""，
                   #   于是 turns.jsonl 根本回答不了"计算器到底返回了什么"。
                   "tool_result": (acts[-1].get("result", "") if acts else ""),
                   # 只有走检索那条路才填（同 run_tool 那条规矩）；有料说明至少一步查过库
                   # ★ 用 obs 而不是 opts：动作步的 retrieval_path 恒为空，
                   #   拿它收尾会把上一次真实检索引擎（rerank）覆盖成 ""。
                   "retrieval_path": (obs[-1].get("retrieval_path") or "") if obs else "",
                   "steps": steps, "decision": first_decision, "timings": dict(timings),
                   "exit": exit_reason}
            return


def rag_pipeline(user_query:str, top_k=8):
    """
    复用逻辑 -- 用户输入 -- 判断是否需要激活RAG -- 调用RAG模型 -- 返回结果
    :param user_query: 检索用的查询词（路由给的，未必等于用户原话）
    :param top_k: 要几**份**资料；由路由决定（见 TOOLS 里 search_knowledge 的参数）。
                  ⚠️ C1 之后语义变了：以前是"几条 chunk"，现在是"几份不同资料"——
                  一份可能由原文里相邻的好几块拼成（近一半坑位原本是同一道题的碎片）。
    :return: (retrieved_chunks, context_text, retrieval_path)
             retrieval_path 是 "rerank" 或 "rrf_fallback"（C3 加的）—— 让调用方能把
             "这次走的是哪条检索路"记进日志。
             ⚠️ 为什么走**返回值**而不是模块全局：步骤 4 之后本函数跑在线程池里，
                两个并发请求会同时进来；用全局变量的话，A 请求可能读到 B 请求的路径。
                （这是 C3 顺手排除掉的一个坑 —— 改 async→def 会让"全局变量"这类
                 隐患从"平时没事"变成"真的会撞"。）
             ⚠️ eval_generation.py 的 retrieve() 早就是"返回 (结果, 走的哪条路)"这个
                形状了，这里跟它保持一致。
    """
    query_emb = get_batch_embedding([user_query],my_embedding)[0]
    # C1：先把召回放大到"够拼出 top_k 份"的深度（实测约 4 条候选才拼得出 1 份资料）。
    # 放大**不花额外时间**：精排对整个池子一次算完，最后切几刀都一样（尺子量过）。
    recall_n = recall_for(top_k)
    # B2 rerank检索：content + question 双路各召回 recall_n 条合成候选池，
    # 再让 bge-reranker-v2-m3 读 "用户提问 + (chunk标题+正文)" 精排
    # (尺子实测：hit@1 76%→96%，hit@3/hit@8→100%；27565 由 @7 提到第1名)
    retrieval_path = "rerank"
    try:
        # bm25_pool：B1 复活赛（2026-09-19 上线）。BM25 命中**只往候选池里加，不投票** ——
        # 它加进来的每条都要跟别人一样过精排才可能进前 8，所以挤不掉谁。
        # 难题集实测：all@8 80%→100%、recall@8 85%→100%、挤掉 0 题。
        # 用的是 title 版索引（72MB 内存），**不是** B1 那份正文索引（958MB，装不下）。
        hits = rerank_search(client, collection_name, query_emb, user_query, top_k=recall_n,
                             bm25_pool=BM25_POOL_PROD)
    except Exception as e:
        # 兜底：reranker 首次加载/推理失败（如显存不足）时回退 A5 双路 RRF，服务不中断。
        # 注意 RRF 路也把 id 带出来了，所以它照样能拼接 —— 两条路的组装方式完全一样。
        # each_k 必须跟主路一样放大：rrf_search 的默认 each_k=8 意思是"每路只粗召回 8 条"，
        # 两路去重后最多 16 条，按每份约 2.46 块算连 6 份都拼不出（上面第 488 行注释说的
        # "放大到够拼出 top_k 份的深度"，在 try 分支做到了，except 分支原先漏了）。
        #
        # ★ C3：这次回退**必须自报家门**。它是本项目最典型的"降级伪装成正常" ——
        #   rerank→RRF 会让 hit@1 从 96% 掉到 76%（尺子实测），但答出来的东西长得
        #   一模一样：用户看不出来，日志里也查不到，于是"这几天回答质量怎么下降了"
        #   变成一个查不出原因的问题。正面榜样是同文件的 by_fallback（路由兜底会标记）。
        retrieval_path = "rrf_fallback"
        print(f"[rag_pipeline] rerank 失败，回退双路 RRF：{e}")
        applog.log_degraded("rerank 失败 → 回退双路 RRF（检索质量 hit@1 96%→76%）", repr(e))
        hits = rrf_search(client, collection_name, query_emb, top_k=recall_n, each_k=recall_n)

    # C1：拼接（同 title 且 id 差 1）→ 取前 top_k 份 → 按块裁到预算内。
    # 预算 RAG_CONTEXT_BUDGET 来自引擎（云端 12000 / 本地 6000，由上面的 import * 带进来）。
    built = build_context(hits, top_n=top_k, budget=RAG_CONTEXT_BUDGET)
    # 前端展示：一条 = 一**份**资料，不是一条 chunk。
    # 溯源标 title（原问题）而不是 source —— source 是数据文件路径，对用户零信息量。
    retrieved_chunks = [{
        "title": g["title"],
        "score": round(float(g["score"]), 4),
        "n_merged": g["n_merged"],   # 由几块拼成（1 = 没拼上）；前端显示"k段合并"
        "ids": g["ids"],             # 参与拼接的 chunk id，出问题时靠它回查
        "text": g["text"],
    } for g in built["groups"]]
    return retrieved_chunks, built["context"], retrieval_path

# ============================================================
#  E1：给每个浏览器种一个长期 uid（认人用）
#
#  为什么是**中间件**，不是在四个端点里各写一遍：
#    这正是本项目最恨的那句「两份实现必然漂移」—— 四个端点就是四份。
#    中间件在所有请求上跑一次，永远只有一份实现。
#
#  ★ 它只做三件事：读 cookie → 没有就现生成一个 → 种回响应上。
#    不碰会话存储、不读盘、不加锁 —— 端点本身已经跑在线程池里了，
#    中间件再拖一下事件循环，拖的是**所有**请求（连 static 图片都算）。
#
#  ★ 只在【没有】cookie 时才 set_cookie。已有的不动它：
#    每次请求都重发一遍的话，uid 就变成了一次性的，"长期"两个字就没了。
#
#  ★ 它现在**有人用了**（E1-b 之后）：三个 /chat* 端点都从 sessions 里读这个 uid
#    的历史。中间件负责"生成并告知"，端点负责"按它查" —— 生成的地方只有这一处。
#
#  ★ 实测过的边界（TestClient 探针，不是猜的）：
#      200 → 种上了   404 → 种上了   500 → **种不上**
#    500 漏是因为 call_next 会把异常原样再抛出来，本中间件就没了"改响应头"的机会
#    （本项目没注册请求期的 exception_handler）。**不影响使用**：首页和三个接口
#    正常都是 200，一个新浏览器只要有一次成功请求就种上了。
#    没为它加 exception_handler —— 那等于为一个不会发生的场景多养一个部件。
#
#  ★★ 2026-10-13（E3 同批）：uid **钉死**了。身份不再由客户端决定 ——
#     cookie 是按 host 分域的（localhost / 127.0.0.1 / 局域网 IP 是三个 cookie jar），
#     同一个浏览器会拿到三个不同的 uid。上面那条"实测边界"和"只在没有 cookie 时种"
#     依然成立，只是**谁的身份**这件事已经不看了：一律 UID_PINNED。
#     下面 `had or uuid4` 那半截留着是多用户那个缝 —— 把 session.UID_PINNED 改成 ""
#     就自动退回旧行为（那时它们才是活的）。详见 session.py 里 UID_PINNED 的注释。
# ============================================================
@app.middleware("http")
async def ensure_uid(request: Request, call_next):
    had = request.cookies.get(UID_COOKIE)
    uid = UID_PINNED or had or uuid.uuid4().hex
    # ★ 挂一份到 request.state 上，给**这一次**请求的端点用。
    #   为什么不能只靠 cookie：浏览器**第一次**来的时候请求里根本没有 cookie ——
    #   中间件是往"回信"上种的，那封信还没发出去呢。端点要是只读 cookie，
    #   第一次访问就拿到空 uid → 这一轮历史落不了盘，用户的"第一句话"凭空消失。
    #   中间件是**唯一**决定"这次算谁"的地方，顺手告诉端点，就不会有两处各算一个。
    request.state.uid = uid
    response = await call_next(request)
    if had != uid:
        # ★ 条件从 `not had` 改成 `had != uid`：钉死之后浏览器里那个旧值是**错的**，
        #   不能留着它跟服务端不一致 —— _verify_e1b.py / _verify_e2.py 是直接读
        #   `s.cookies.get("rag_uid")` 的，以后任何"从 cookie 读身份"的代码都会读到那个漂移值。
        #   顺手纠正过来，让两边永远一致（不是为了再信它）。
        # httponly：JS 不需要读它（也就偷不走）。
        # samesite=lax：本项目同源部署，没有跨站场景，lax 是最省事的稳妥值。
        response.set_cookie(UID_COOKIE, uid, max_age=UID_MAX_AGE,
                            httponly=True, samesite="lax")
    return response


def _uid(request: Request) -> str:
    """拿这次请求的 uid（中间件放在 request.state 上的那个）。

    ⚠️ 为什么绕一层 getattr，不直接 `request.state.uid`：
      两把尺子（test_agent_plumbing / test_degradation）是用 ast 把端点函数**抠出来**、
      塞一个假 Request 进去跑的 —— 那上面**没有中间件**，也就没有 state。
      这里直接读会 AttributeError，于是尺子会红在一个跟它要测的东西毫无关系的地方。

    拿不到就返回空串：会话功能降级成"没有历史"，端点照常跑完。
    （降级的前提是降完之后还能干活 —— 这是本项目一以贯之的那条。）
    """
    return getattr(getattr(request, "state", None), "uid", "") or ""


# ============================================================
#  E3：长期记忆的**唯一**读取出口
#
#  ★ 全项目读 memory.jsonl 的地方只有下面这一个函数（test_memory.py 第 9 节用 AST 钉着）。
#    为什么非要唯一：读取一旦散开，就会出现"有的路有记忆、有的路没有" ——
#    它不报错、不崩溃，只是"这个功能有时候不灵"，属于最难查的那一类。
#
#  ★ 为什么不做成工具让路由决定：路由只会在"它已经怀疑有记忆"时才去查，
#    而「帮我把之前说的那个参数算一下」里一个信号都没有 → 做成工具 = 这类追问永远漏召回。
#    所以是**无条件召回 + 阈值把关**（把关的从"路由"换成了"分数"，
#    路线图那条「误召回比漏召回更糟」不变 —— 宁可漏，也不塞一条可疑的）。
#    代价：多数轮次里这一段算完就丢（多半一条都不够分），那是知道的成本。
# ============================================================
def _mem_encode(texts):
    """把一串文本编成归一化向量。抽成一个模块级函数是为了留一个"注入点" ——
    尺子要能塞一个确定性的假编码器进来（不然测一次召回要等模型加载几秒）。
    ★ 跟知识库检索用的是**同一种**编码方式（get_batch_embedding，不加任何 query 前缀，
      见 rag_pipeline 开头那句）—— 两边前缀不一样的话，分数就不可比了。
    """
    return get_batch_embedding(list(texts), my_embedding)


def memory_context(uid, question):
    """取这一轮该注入的长期记忆 → (文本, 命中清单)；取不到就是 ("", [])。

    ★ 为什么"取不到"返回空串，而不是"（没有相关记忆）"这种占位符：
      空手而归和没有记忆，对模型是**同一件事**；写了占位符，模型会把
      "我记得没有"本身当成一个事实去回答（"根据我的记忆，你还没告诉过我…"）。

    ★ 为什么吞掉异常却必须记一条日志：这是 B-11「兜底必须自报家门」。
      编码器挂掉时表现只是"它怎么不记得了" —— 跟"这一轮本来就没相关记忆"
      长得**一模一样**，不记日志的话整个 E3 观察期都查不出来。
    """
    if not uid or not (question or "").strip():
        return "", []
    try:
        hits = memories.recall(uid, question, encode=_mem_encode)
    except Exception as e:
        applog.log_degraded("长期记忆召回失败（这一轮不注入记忆）",
                            f"{type(e).__name__}: {e}")
        return "", []
    if not hits:
        return "", []
    hits = _drop_profile_overlap(uid, hits)
    if not hits:
        return "", []
    # 只回传**数据**（一行一条）；加护栏措辞是引擎里 _memory_block 的活 ——
    # 跟 think_question 产出分析、_intent_block 负责措辞是同一个分法。
    # ★ 每条都先压掉换行：记忆是从**用户输入**里抽出来的文本（模型输出 = 不可信输入），
    #   它里面要是能带 \n，就能在 system 提示词里**伪造出一个新段落**（比如伪装成"参考资料："）。
    #   项目当初把 analysis 从客户端挪到服务端防的正是这一类 —— 这是那个口子唯一的回流路径。
    return "\n".join("  · " + h["text"].replace("\n", " ") for h in hits), hits


def _drop_profile_overlap(uid, hits):
    """把**已经在画像里生效**的那几条从召回结果里剔掉 —— 「记忆让路」。

    ★ 为什么是记忆让路、不是画像让路：属性/偏好/硬约束（「我的显卡只有 4GB」）
      是**每一轮都该知道**的东西。让画像让路 = 它继续受 0.50 阈值管 ——
      问偏一点就一句都不注入，而"我的显卡多大"根本不该取决于这一轮问得像不像。
      让记忆让路则零风险：那条事实照样每轮都在（在画像那一段里）。
    ★ 同一句话在 system 提示词里出现两次（一次当画像、一次当记忆）纯属白占预算，
      而且会让模型以为"这事被强调了两遍"。
    ★ 失败时**原样返回**（不过滤）：重复注入一句真话是无害的，
      而"因为过滤挂了所以连记忆都没了"是有害的 —— 出错时选无害的那个方向。
    """
    try:
        pkeys = profiles.keys(uid)
        if not pkeys:
            return hits
        return [h for h in hits if memory_store.norm_key(h["text"]) not in pkeys]
    except Exception as e:
        applog.log_degraded("画像/记忆去重失败（这一轮不过滤，可能重复注入）", repr(e))
        return hits


# ============================================================
#  F：用户画像的**唯一**读取出口（跟上面 memory_context 对称）
#
#  ★ 这里**没有编码器、没有阈值** —— 跟记忆那边是两套完全不同的取用逻辑，别抄错：
#      记忆：一堆条目 → 算余弦 → 大于阈值才拿 → 最多 3 条（可能一条都没有）
#      画像：一张表   → 全拿（生效的那些）→ 一条不落
#    为什么画像敢无条件全给：它是"名片"，不是"日记" —— 结构固定、有上限
#    （9 个槽位 / 多值槽位最多 MAX_EFFECTIVE 条 / 总长 MAX_BLOCK_CHARS），
#    所以它的成本是**有天花板且事先算得出来**的。记忆是无限增长的，才必须有闸门。
#
#  ★ 读只有这一处出口（test_profile.py 用 AST 钉着，同记忆那边第 9 节的理由）：
#    读取一旦散开，就会出现"有的路有画像、有的路没有" —— 不报错、不崩溃，
#    只是"这个功能有时候不灵"，属于最难查的那一类。
# ============================================================
def profile_context(uid):
    """取这一轮该注入的画像 → (文本, 条目清单)；取不到就是 ("", [])。

    ★ 返回值形状**跟 memory_context 一模一样**（那条也是 (文本, 命中清单)）。
      不是巧合，是同一个分法：这里只出**数据**（一行一条），加护栏措辞是引擎里
      _profile_block 的活。第二个返回值就是给 log_turn 的 `profile_injected` 用的 ——
      要是只回文本，日志那行就得**再读一次**画像库，那就多出了一个注入读出口
      （这正是 test_profile.py 用 AST 要钉死的东西）。
    ★ 跟 memory_context 一样**不做 timings**：这里没有 bge 调用，微秒级，
      在耗时表里加一项只是噪声（那一项是给"一次编码几十毫秒"留的）。
    ★ 每条值都再压一次换行：写入时就压过了（profile_store._flat），
      这里是**第二道**。不是多余 —— 这个函数的输入是磁盘上那个文件，
      而文件是可以被人手改的。
    """
    if not uid:
        return "", []
    try:
        eff = profiles.effective(uid)
    except Exception as e:
        # B-11：读失败的症状是"画像怎么没了"，跟"画像本来就是空的"**长得一模一样**。
        applog.log_degraded("画像读取失败（这一轮不注入画像）", f"{type(e).__name__}: {e}")
        return "", []
    if not eff:
        return "", []
    # effective() 是按 SLOTS 顺序建的 dict，所以这里的顺序**稳定** ——
    # 同一份画像每轮拼出来必须逐字一样，否则"回答怎么变了"就多出一个查不出的变量。
    # ★ 上限**边拼边算**，不是拼完再切：这样 `items` 跟 `text` 从构造上就是同一批东西，
    #   不需要事后反推"哪几行活下来了"（那种反推脆得很，改个分隔符就错）。
    #   截断只在**行边界**上发生 —— 半句话注入进去比没注入更坏。
    #   撞上限**不逐轮记日志**：这是设计好的天花板（同 trim_history 那条），不是故障；
    #   想核"到底注入了什么"，看 turns.jsonl 的 profile_injected —— 正是下面这个 items。
    lines, items, used = [], [], 0
    for slot, es in eff.items():
        vals = "、".join(e["value"].replace("\n", " ") for e in es)
        line = "  · " + profile_store.SLOT_LABELS.get(slot, slot) + "：" + vals
        # `lines` 非空才判断放不放得下 → 第一行无论多长都留下（宁可超一点，
        # 也不要"有画像却一条都不注入"这种更坏的结果）
        if lines and used + len(line) + 1 > profile_store.MAX_BLOCK_CHARS:
            break
        lines.append(line)
        used += len(line) + 1
        items.extend({"slot": slot, "value": e["value"]} for e in es)
    return "\n".join(lines), items


def _profile_groups(uid) -> list:
    """面板用：[{"slot","label","rows":[...]}, ...]，顺序 = SLOTS（**不是字母序**）。

    ★ 为什么在 Python 里分组而不是模板里 `groupby`：Jinja 的 groupby 会**按属性排序**，
      槽位名一排序就变成字母序（identity / interests / preferences…），
      而那套顺序是"从"你是谁"到"你纠正过什么"的人话顺序，排乱了就不好读了。

    ★ 出错时返回 **[]**（不往上抛）：这里渲染的是**整个首页**，
      面板读不出来只该是"面板空着"，不该是白屏。跟 log_turn / remember_turn 同一条规矩：
      **副产品不该把主流程拖下水**。但要留一行痕（B-11），否则跟"画像本来就是空的"分不出。
    """
    try:
        rows = profiles.entries(uid)
    except Exception as e:
        applog.log_degraded("画像面板读取失败（面板空着，页面照常）", repr(e))
        return []
    groups = []
    for row in rows:
        if not groups or groups[-1]["slot"] != row["slot"]:
            groups.append({"slot": row["slot"], "label": row["label"], "rows": []})
        groups[-1]["rows"].append(row)
    return groups


def _page_context(request, **extra) -> dict:
    """渲染 index.html 需要的**公共**上下文。

    ★ 为什么必须合到一个函数：**有两处**在渲染 index.html —— `/`（首页 / 切完会话跳回来）
      和 `/chat`（整页提交那条老路的兜底）。两边都要带会话列表和历史，各写一份
      就是 C1 那句「两份实现必然漂移」：改了一处忘了另一处，症状是**某一页的抽屉空着**，
      不报错、不崩溃，只是"有时候列表没东西"，查起来最费劲的那种。

    ★ `turns`（历史）和 `sessions`（列表）都从 sessions 那一个 store 出 —— 它们是同一份
      内存的两个切面，不可能对不上。要是让模板自己去读文件拼历史，就会出现
      "列表里有这一段、点进去却是空的"。

    :param extra: /chat 那一路把 question / answer / chunks / … 塞进来。
    """
    uid = _uid(request)
    ctx = {
        "sessions": sessions.list_sessions(uid),
        "turns": sessions.dialog(uid),
        # ★ uid 短码显示在抽屉左下角：uid 要是哪天漂了（换 localhost / 换浏览器），
        #   这个数字会变 —— 那是"我的记忆怎么没了"最早的可见信号。
        "uid_short": (uid or "—")[:8],
        "uid_full": uid or "",
        # ★ F：右上角「我的画像」面板的数据。为什么它**不能省**（路线图 F4）：
        #   画像每轮都在生效，错了会把**每一次**回答都带偏，而用户**看不出来** ——
        #   唯一能发现的办法就是**能看见它**。跟 B-11「兜底必须自报家门」同一条道理：
        #   **不要让一个持续生效的东西隐身。**
        "profile_groups": _profile_groups(uid),
    }
    ctx.update(extra)
    return ctx


# 定义路由
@app.get("/",response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html",
                                      context=_page_context(request))


# ============================================================
#  「新对话」—— E1-b 才长出来的东西
#
#  为什么它现在才可能存在：以前"新对话"只能在浏览器里做（清 sessionStorage），
#  服务端手里没东西可清。现在历史归服务端管，换个 session_id 就真的翻篇了。
#
#  ★ 用 303（See Other）而不是 302：303 明确要求浏览器**改用 GET** 去取那个地址。
#    直接 302 的话，有些浏览器会把原来的 POST 原样转发过去，变成又提交一次。
#  ★ 故意做成一个普通 HTML 表单（不用 fetch）：这样**没有 JS 也能用**。
#    "新对话"是个兜底功能，不该跟 JS 同生共死。
# ============================================================
@app.post("/session/new")
def new_session_endpoint(request: Request):
    uid = _uid(request)
    # ★ F：**离开这一段**这个动作，就是画像的抽取时机之一。
    #   必须摆在 new_session **前面** —— 切完再取就取到新那一段（空的）了。
    #   摆在这儿不是随手放的：这是全项目**唯一**"一段会话真的结束了"的地方
    #   （路线图 F3 说的"每次会话结束时"在代码里只有这一个对应物；
    #    另一条路 `select` 只是切走，也是离开，所以那边也要调）。
    profile_on_leave(uid)
    sessions.new_session(uid)
    return RedirectResponse("/", status_code=303)


# ============================================================
#  切换会话 —— 点抽屉里那一条，把"当前这一段"挪过去
#
#  ★ 这是**客户端唯一能影响会话状态**的地方（表单里带一个 sid 过来），
#    所以取值必须过 `SessionStore.select` 那道归属校验：sid 不属于这个 uid
#    就一个字节都不改。不校验的话，"传谁的 sid 就能读谁的对话"正是 E1 要堵的那个洞。
#  ★ 切完之后 `/chat` 那三个端点**一行都不用改** —— 它们读写的都是"当前那一段"，
#    服务端自己知道当前在哪。这就是当初选"服务端记 current"而不是"前端每轮带 sid"
#    换来的：客户端少一个字段，端点少一处入参校验。
#  ★ 303 而不是 302（同「新对话」的理由）：303 明确要求浏览器改用 GET 去取那个地址。
#    而这里**必须**是 GET —— 切换成功后用户按 F5 刷新，不能又提交一次表单。
#  ★ 用普通表单 + POST，不用 fetch：跟「新对话」同款，没有 JS 也要能用。
# ============================================================
@app.post("/session/select")
def select_session_endpoint(request: Request, sid: str = Form("")):
    uid = _uid(request)
    # ★ F：切走也是"离开这一段"，同样要抽一次（理由同 /session/new）。
    #   ⚠️ 点了**当前**那一段不算离开 —— 不加这道判断的话，用户在抽屉里
    #      随手点一下当前会话就会触发一次抽取，那是纯浪费（而且会写一次水位线）。
    if sid and sid != sessions.current_sid(uid):
        profile_on_leave(uid)
    if not sessions.select(uid, sid):
        # B-11：静默降级必须上报自身。走到这里只有两种可能 ——
        # 页面是旧的（那条会话在别的浏览器 / 已经被重建过），或者有人在乱传 sid。
        # 两种都该在 logs/app.log 留一行；界面上不报错（跳回列表就是了，用户自己会看见）。
        applog.log_degraded("会话切换失败（sid 不属于这个 uid 或已不存在）",
                            f"sid={sid[:12]}")
    return RedirectResponse("/", status_code=303)


# ============================================================
#  F：删掉画像里的一条
#
#  ★ 这是全项目**第一个删除路由**（`MemoryStore.delete` 早就存在，但一直没接过 HTTP）。
#    为什么画像非有它不可：画像**每轮都生效**，一条错的会带偏每一次回答 ——
#    看得见只是第一步，**改得动**才算真的可控。没有删除按钮的话，用户看见一条错的
#    只能干瞪眼，或者去手工编辑那个 JSON 文件。
#  ★ 删掉单值槽位**最新**那条 = **回滚到上一条**（"生效 = 最新那条"的定义直接给的），
#    所以 F3 要的"能回滚"不需要另做一套版本机制 —— 这个按钮就是它。
#  ★ 删不到**不报错**：`ProfileStore.delete` 的 docstring 明确说"根本没这条不是错误"。
#    页面是旧的、或者有人乱传 eid，跳回列表就是了（跟会话切换失败那边的处理不同 ——
#    那边是"客户端发来的东西不对"，这边只是"这条已经没了"，不是同一个性质）。
#  ★ 删**成功**要留一行痕：删掉的是一条**持续生效**的东西，
#    事后"画像怎么变了"必须查得出来。为什么不记正文 —— 那一条在被注入的每一轮里
#    都已经躺在 turns.jsonl 的 profile_injected 里了，再抄一份就是第二个真相。
# ============================================================
@app.post("/profile/delete")
def profile_delete_endpoint(request: Request, eid: str = Form("")):
    uid = _uid(request)
    if profiles.delete(uid, eid):
        applog.log_event(f"画像删了一条（eid={eid[:12]}）")
    return RedirectResponse("/", status_code=303)

def _is_on(value) -> bool:
    """把前端开关的值转成 bool。

    浏览器里勾选框【不勾时什么都不提交】，后端就分不清"关掉了"和"压根没这个字段"，
    所以前端没让勾选框直接带 name，而是用隐藏字段显式带 "1"/"0" 过来（见 index.html）。
    这里顺手把几种常见写法都认了，以后换控件也不用改后端。
    """
    return str(value).strip().lower() in ("1", "on", "true", "yes")


# ============================================================
#  深度思考的流式那一跳 —— 不渲染页面，只把字一个个推给浏览器
#  算好的分析**存在服务端会话里**（E1-b 之前是塞进隐藏字段、经浏览器回传），
#  紧接着的正经 /chat 直接取用。
#
#  为什么拆成"流式算一遍 + 整页提交再算剩下的"两段，而不是一个请求流到底：
#    一个请求流到底意味着结果页那几张卡（思考/工具/来源/回答）全都要由 JS 搭出来，
#    而现在是服务端渲染的 —— 那是把前端数据流整个翻一遍。
#    分两段的话，流式只负责"让等待有东西可看"，其余一行不用改；
#    而且分析文本只算一次（第二段从会话里取出来直接用，不再调模型），不浪费。
# ============================================================
@app.post("/chat/think")
async def think_stream_endpoint(request: Request, question: str = Form(...)):
    """流式跑第一次调用（深度思考），用 ndjson 把增量推给浏览器。

    协议用 ndjson（一行一个 JSON），不用 SSE：SSE 那套 data:/event:/空行 的帧格式
    是给"一个连接上跑多种事件流"准备的，我们只有一个流、一种数据，
    前端按行 split 就够 —— 少一层规范就少一层出错的地方。
    """
    # ★ E1-b：历史从服务端读，不再收客户端传的 history_json。
    #   （原先是 trim_history(json.loads(history_json)) —— 客户端递什么就信什么。）
    uid = _uid(request)
    history_msgs = trim_history(sessions.history(uid))

    def gen():
        buf = []
        try:
            for delta in think_question_stream(question, history_msgs):
                buf.append(delta)
                yield json.dumps({"type": "delta", "text": delta},
                                 ensure_ascii=False) + "\n"
            analysis = "".join(buf).strip()
            # ★ E1-b：把算好的分析**存在服务端**，供紧接着的 /chat(或 /chat/stream) 取用。
            #   以前是让浏览器用隐藏字段带回去的 —— 客户端能改的东西进了系统提示词，
            #   就是提示词注入。现在客户端连碰都碰不到。
            sessions.set_analysis(uid, analysis)
            # 这一条仍然发给前端：它要用来判断"思考这一跳成功了没"，
            # 内容本身它已经逐字显示了，不靠这条。
            yield json.dumps({"type": "done", "analysis": analysis},
                             ensure_ascii=False) + "\n"
        except NotImplementedError:
            # 本地引擎还没做流式。明确告诉前端"别等了"，它会照常提交表单走老路。
            # 注意这里是 yield 一条消息、不是返回 500 —— 前端得能收到并优雅退场。
            yield json.dumps({"type": "unsupported"}, ensure_ascii=False) + "\n"
        except Exception as e:
            # 出错也一样：告诉前端，让它退回整页提交（那边会正经报一次错，
            # 页面上也能看到原因）。这里要是抛出去，用户只会看到"思考区卡住了"。
            yield json.dumps({"type": "error", "message": repr(e)},
                             ensure_ascii=False) + "\n"

    # 同步生成器，Starlette 会把它放进线程池里跑（不会阻塞事件循环）
    return StreamingResponse(gen(), media_type="application/x-ndjson")


# ============================================================
#  往浏览器发东西的两个小工具（流式那条路专用）
# ============================================================
def _ev(obj) -> str:
    """把一条事件编成 ndjson 的一行。

    ensure_ascii=False：转义成 \\uXXXX 前端照样能解析，但**控制台里看不懂** ——
    出问题时要拿真请求去比对，能直接读出中文省一轮排查。
    """
    return json.dumps(obj, ensure_ascii=False) + "\n"


def _frag(name, **ctx) -> str:
    """把一张卡渲染成 HTML 字符串 —— 流式时把"卡"本身发到浏览器。

    ★ 为什么卡要在**服务端**渲染（而不是让 JS 拼）：
      否则同一张卡就有两份实现（Jinja 一份、JS 一份），改一处必漏一处 ——
      这正是 C1 记下的"两份实现必然漂移"。所以模板拆成了 _frag_*.html，
      index.html（整页渲染）和流式端点**共用同一份**。
      前端那边就只剩一句 innerHTML 塞进去，一个标签都不用自己造。

    渲染失败不让整轮问答挂掉：少一张卡比答不出来强。但**必须留痕** ——
    "为什么这次页面上少了资料卡"得查得到（C3 那条：失败必须可见）。

    返回空串时：调用方**照发**那条事件（事件里 html 是空的），前端 addCard 见到空串
    就直接不建卡 —— 少的是卡，不是整轮问答。多一条空事件在线上是无害的，
    而在服务端加一个 if 把它拦掉，只是把同一个判断写两遍。
    """
    try:
        return templates.get_template(name).render(**ctx)
    except Exception as e:
        applog.log_degraded(f"渲染卡片模板 {name} 失败 → 返回空串（页面上少这张卡）", repr(e))
        return ""


# ============================================================
#  ★ 2026-09-19：整条链路的流式 —— 回答边生成边显示
#
#  为什么要新开一个端点、而不是把 /chat 改掉：
#    /chat 是**服务端整页渲染**的，它必须等全部算完才吐得出那一整个 HTML。
#    改它 = 结果页那几张卡全得由 JS 搭出来，那是把前端数据流整个翻一遍。
#    所以：/chat 原样留着（老路 + 没 JS 的兜底），新端点只负责"让等待有东西可看"。
#
#  协议是 ndjson（一行一个 JSON），跟 /chat/think 一致。事件表：
#    {"type":"answer_open","html"}   答案卡的骨架 —— 最先发，用户立刻看见"在答了"
#    {"type":"route",      "html"}   工具选择卡（路由一完就发，先让用户知道选了哪个工具）
#    {"type":"sources",    "html"}   资料卡（检索完就发，这时回答还没开始生成）
#    {"type":"delta",      "text"}   回答的增量 —— 前端直接追加到答案卡里
#    {"type":"timings",    "html"}   分步耗时（全部跑完后补进路由卡里那个占位）
#    {"type":"done",  "question", "answer"}   这一轮结束（前端据此存对话记忆）
#    {"type":"error",      "message"}
#    {"type":"unsupported"}          引擎不支持流式（本地）→ 前端退回整页提交
#
#  ⚠️ answer_open 必须排在 route/sources **前面**发：三张卡是按到达顺序追加进
#     #results 的，DOM 顺序 = 页面顺序。发晚了答案卡就被顶到下面去了。
# ============================================================
@app.post("/chat/stream")
def chat_stream_endpoint(request: Request, question: str = Form(...),
                         deep_think: str = Form("0")):
    """流式跑完整条链路（路由 → 检索 → 生成），把过程边算边推给浏览器。

    用 `def` 不用 `async def`：跟 chat_endpoint 同理，函数体全是同步代码
    （route_tool / run_tool 里有 requests、Milvus、bge），写成 async 会把
    整个服务冻住。Starlette 对同步路由**和同步生成器**都会自动丢进线程池。
    """
    if not STREAM_OK:
        # 本地引擎还没做流式。**在开工之前**就把它说清楚 ——
        # 不能让路由卡、资料卡先发出去，再告诉前端"其实流不了"：
        # 用户看到的半截东西要收回来，模型调用还白跑一轮。
        def gen_no():
            yield _ev({"type": "unsupported"})
        return StreamingResponse(gen_no(), media_type="application/x-ndjson")

    # ★ E1-b：历史和分析**都从服务端拿**。上面那段"解析失败就降级成空历史 +
    #   log_degraded"整个不需要了 —— 客户端递的东西已经不参与这条链路，
    #   也就没有"客户端递坏了"这回事。少一种坏法。
    uid = _uid(request)
    history_msgs = trim_history(sessions.history(uid))
    # ★ take 是"取走并清空"：这份分析只属于紧跟着的这一轮。
    #   ⚠️ 已知代价：万一流式这条路挂了、前端退回去整页提交 /chat，
    #      那边就取不到分析了（这里已经取走了），会自己再算一遍 —— 多花一次模型调用。
    #      这是**故意的**取舍：宁可偶尔多算一次，也不要"没取走"导致下一轮
    #      拿着上一轮的分析去路由（那种错查都查不出来）。降级的方向选"慢一点"而不是"错一点"。
    #   strip 一下：**空白不算分析** —— 否则模型只吐了几个空格也会被当成
    #   "分析已经有了"，这一跳的深度思考就被白跳过了。这条不变式由**消费方**守住
    #   （写入方 /chat/think 已经 strip 过一次，但那条路将来可能多出别的写入口）。
    analysis = sessions.take_analysis(uid).strip()

    def gen():
        # ⚠️ 里面一律用 analysis_text，**不要**去赋值外层的 analysis。
        #    踩过的坑：原来这里写的是 `analysis = think_question(...)`，于是 analysis
        #    变成了 gen 的局部变量 —— 开关关掉（那句赋值不执行）时，下面 log_turn 里
        #    读 analysis 直接 UnboundLocalError。而且它发生在**流已经发完之后**
        #    （done 都发出去了），表现是"回答看着正常、但这一轮根本没落盘"，
        #    查起来非常绕。改个名，让这个坑不可能再被踩回来。
        analysis_text = analysis
        timings = {}
        decision = None
        retrieved_chunks = []
        final_answer = ""
        tool_result = ""
        retrieval_path = ""
        traceback_text = ""
        # ★ G1：循环跑了哪几步。同下面 memory_text/profile_text 那条理由 ——
        #   必须在 try **之前**先有默认值：循环在 route_tool 那一步就炸时，
        #   log_turn 在 try 外面，读它会 NameError，表现是"回答看着正常、
        #   但这一轮根本没落盘"，查起来非常绕。
        agent_steps = []
        # ★ E3：这两个也必须在 try **之前**先有默认值。
        #   踩过的坑同下面那段注释（原来 analysis 那个 UnboundLocalError）：路由/召回炸了
        #   就会跳过赋值，而 log_turn 在 try**外面** —— 它会 NameError，
        #   表现是"回答看着正常、但这一轮根本没落盘"，查起来非常绕。
        memory_text, memory_hits = "", []
        profile_text, profile_entries = "", []   # ★ F：同一条理由，见上面那段
        try:
            # 0. 先把答案卡的**骨架**发出去。用户在路由还没跑完时就能看见这张卡，
            #    知道"问题收到了、在答了"。html 里的 answer 是空的，等 delta 往里填。
            yield _ev({"type": "answer_open",
                       "html": _frag("_frag_answer.html", question=question, answer="")})

            # 1. 深度思考（可选）。正常情况下 /chat/think 那一跳已经流式算过一遍，
            #    算好的分析存在服务端会话里（E1-b：不再经浏览器回传）——
            #    那就一次模型调用都不花，只记一段耗时。
            #    这里只兜"服务端没有"（比如开关是前端自己关的、/chat/think 中途出错）。
            if _is_on(deep_think):
                if analysis_text:
                    print("[chat_stream] 用服务端存的分析（/chat/think 那一跳算的），跳过这次模型调用")
                else:
                    _t = time.perf_counter()
                    analysis_text = think_question(question, history_msgs)
                    timings["深度思考"] = time.perf_counter() - _t

            # 2+3. ★ G1：路由与派发合并成**循环本体**（agent_loop）——
            #      "路由 → 取数 → 再路由 → …" 走几步由模型自己决定，最后**只生成一次**。
            #      循环沿用它上一层的角色：route/sources/delta 原样转发，
            #      最后那条 "done" 是结果记录（给下面 log_turn 用的，不发浏览器）。
            # ★ E3：召回必须在进循环**之前**取 —— 三条路（检索/闲聊/纯函数工具）都要用，
            #   而 run_tool 是纯派发器、不认 uid（见它的 docstring），所以只能在这儿做。
            #   单独记一项耗时：它是一次 bge 编码（几十毫秒），这个数值得留在日志里。
            _t = time.perf_counter()
            memory_text, memory_hits = memory_context(uid, question)
            timings["记忆召回"] = time.perf_counter() - _t
            # ★ F：画像就在这儿取（不记耗时 —— 它没有编码调用，微秒级，
            #   在耗时表里加一项只是噪声；那一项是给"一次编码几十毫秒"留的）。
            #   摆在记忆**后面**读没有别的原因，只是"先取按需的、再取无条件的"读起来顺；
            #   两者互不依赖（记忆让路的过滤在 memory_context 内部就做完了）。
            profile_text, profile_entries = profile_context(uid)
            # ★ ask_user 的限量守卫现在由循环**每步**过一遍（guard 回调）——
            #   循环跑在第 2 步才选中 ask_user 时，也必须在发卡**之前**判完，
            #   否则卡上显示"选了 ask_user"、下面却冒出一堆资料，像见鬼了。
            _t = time.perf_counter()
            for ev in agent_loop(question, history_msgs, analysis_text,
                                 memories=memory_text, profile=profile_text,
                                 stream=True,
                                 guard=lambda d: _guard_ask(d, question, uid),
                                 # ★ agent_steps 是**外面那个列表对象**，循环就地往里记。
                                 #   循环中途炸掉时，端点手里已经有"跑到哪一步"的记录 ——
                                 #   否则就是"卡发出去了、日志里 tool=None"（C3 那条规矩）。
                                 steps=agent_steps):
                kind = ev["type"]
                if kind == "route":
                    d = ev["decision"]
                    # ★ 只有**第一步**那张算"这一轮选了什么工具"（跟 done 里的
                    #   first_decision 同义）。这行不是为了多步，是为了**炸在第 2 步时**
                    #   日志里仍记得住第一步选了什么 —— 卡早就发出去了。
                    if decision is None:
                        decision = d
                    print(f"[chat_stream] 第{ev['step']}步 → 选中工具 {d['tool']} {d['args']}")
                    # 路由一完就发卡：这是"agent 在干活"最该被看见的一步。
                    # ★ 循环每走一步发一张 —— 前端 `t.routeSec = addCard(ev.html)` 原样吃下，
                    #   **零改动**。卡上带的是**这一步自己**的耗时：路那一跳刚跑完就知道，
                    #   不用等收尾（原来那个 timings={} 的空占位现在有真数了）。
                    yield _ev({"type": "route",
                               "html": _frag("_frag_route.html", decision=d,
                                             tool_result="",
                                             timings={"工具路由": round(ev["seconds"], 2)})})
                elif kind == "sources":
                    # 资料卡也由服务端渲染好再发（前端不造标签）
                    yield _ev({"type": "sources",
                               "html": _frag("_frag_sources.html", chunks=ev["chunks"])})
                elif kind == "delta":
                    yield _ev(ev)
                elif kind == "done":
                    retrieved_chunks = ev["chunks"]
                    final_answer = ev["answer"]
                    tool_result = ev["tool_result"]
                    retrieval_path = ev["retrieval_path"]
                    # ★ 循环给的 decision 是**第一步**那张 —— log_turn 的老字段
                    #   （tool/args/by_fallback/router_raw）说的就是"这一轮选了什么工具"。
                    #   全部步数在 agent_steps 里，一步不少。
                    #   ⚠️ **不要**在这儿 `agent_steps = ev["steps"]`：agent_steps 就是
                    #      传进循环的那个列表对象本身（同一个），重新绑定只会让"它们是不是
                    #      同一个东西"变得看不出来 —— 而炸在第 2 步时，这条绑定关系正是
                    #      "日志里还有没有前几步"的命根子。decision 上一行同理，取到就不再覆盖。
                    if decision is None:
                        decision = ev["decision"]
                    timings.update(ev["timings"])   # 循环里的"工具路由"累加时间
                # "observation" / "timings" 是**循环内部**事件，不转发给浏览器
            timings["执行工具"] = time.perf_counter() - _t

            # 4. 耗时补齐 + 收尾
            yield _ev({"type": "timings", "html": _frag("_frag_timings.html", timings=timings)})
            yield _ev({"type": "done", "question": question, "answer": final_answer})
        except NotImplementedError as e:
            # 引擎**声称**能流（STREAM_OK=True）其实不能 —— 声明和实现不一致。
            # 这不是运行时故障，是配置错误，必须吵一声：它意味着有人改了一边忘了另一边。
            applog.log_degraded("STREAM_OK 与实际不符：chat_stream 抛了 NotImplementedError", repr(e))
            yield _ev({"type": "unsupported"})
        except Exception as e:
            # 同 chat_endpoint 的三条规矩：堆栈落盘、页面只给人话、（见下）日志别留假状态。
            traceback_text = traceback.format_exc()
            applog.log_exception(f"流式处理问题时出错（question={question!r}）", e)
            yield _ev({"type": "timings", "html": _frag("_frag_timings.html", timings=timings)})
            final_answer = "😵 处理你的问题时出错了：" + repr(e)
            yield _ev({"type": "error", "message": final_answer})

            # ⚠️ 有一处**故意**跟 chat_endpoint 不同：那边出错会把 decision/timings 清空。
            #    它的理由是"失效的中间态不该跟错误信息同框"—— 那管的是**页面渲染**，
            #    而这里路由卡早就发出去、显示在用户眼前了，抹不掉。
            #    所以日志照实记：这个工具确实被选了、也确实跑了（是它跑挂了）。

        # 5. 落盘（跟 /chat 同一份 schema，失败只打印不影响这一轮）
        # ★ 时间戳先算一次、两处共用：日志的 ts 和记忆的 source_turn 必须是**同一个值**，
        #   否则"从这条记忆追回那一轮日志"就追不上（差一秒也匹配不上）。
        #   各写一次 time.strftime 就是两份实现 —— 迟早漂移。
        _turn_ts = time.strftime("%Y-%m-%d %H:%M:%S")
        log_turn({
            "ts": _turn_ts,
            "question": question,
            "history_turns": len(history_msgs) // 2,
            "deep_think": _is_on(deep_think),
            "analysis": analysis_text,
            "tool": decision["tool"] if decision else None,
            "args": decision["args"] if decision else None,
            "by_fallback": decision["by_fallback"] if decision else None,
            "router_raw": decision["raw"] if decision else None,
            "tool_result": tool_result,
            "retrieval_path": retrieval_path,
            # ★ E3：这一轮**实际注入**的是哪几条记忆。
            #   为什么连正文一起存（跟上面 chunks 只存 title+id 的规矩**故意不一样**）：
            #   chunks 的正文在知识库里、删不掉；记忆是能被 delete 的 —— 只存 id 的话，
            #   删掉之后这行日志就再也说不清"当时到底注入了什么"。一条记忆只有一句话，撑不大。
            #   没有这个字段，"这几天回答质量怎么下降了"就是个查不出原因的问题（跟 retrieval_path 同理）。
            "memory_hits": [{"id": h["id"], "kind": h["kind"],
                             "score": round(h["score"], 3), "text": h["text"]}
                            for h in memory_hits],
            # ★ F：这一轮**实际注入**的画像。
            #   为什么也连正文一起存：同 memory_hits 那条理由 —— 画像能被删掉，
            #   只存 id 的话删完就再也说不清"当时注入了什么"。
            #   ★ 它同时是**截断**的唯一观测口：profile_context 撞 MAX_BLOCK_CHARS 时
            #     不逐轮写日志（那是设计好的天花板，同 trim_history），
            #     所以"有没有被截掉"只能从这儿看 —— 这个清单给的就是截断之后剩下的。
            "profile_injected": profile_entries,
            "answer": final_answer,
            "chunks": [{"title": c["title"], "score": c["score"],
                        "n_merged": c["n_merged"], "ids": c["ids"]} for c in retrieved_chunks],
            "timings": {k: round(v, 2) for k, v in timings.items()},
            # ★ G1：循环**每一步**干了什么（step / tool / args_json / by_fallback /
            #   router_raw / retrieval_path / n_chunks / seconds）。
            #   没有这个字段，"循环到底跑了几步、多花的那次路由调用花在哪了"就是个
            #   查不出原因的问题 —— 跟 retrieval_path 是**同一条教训**（降级不留痕 = 查不出来）。
            #   ⚠️ 它是"循环跑过没有"的**唯一**证据：页面上那两张卡是渲染层的事，
            #      而这一行是账。两者对不上就说明渲染和留痕没接在同一处。
            "steps": agent_steps,
            "traceback": traceback_text,
            # ★ 这一轮走的是哪条前端路："stream" = 流式；"form" = 整页提交（见 chat_endpoint）。
            #   两份日志要是长得一模一样，"流式那条路是不是更容易失败"这件事就查不出来了。
            "via": "stream",
        })

        # ★ E1-b：把这一轮记进服务端会话 —— 下一轮提问时它就成了"上下文"。
        #   放在 log_turn 后面：日志是"发生过什么"的账，记忆是"下一轮要用什么"的料，
        #   两者互不依赖，但先记账再入料读起来顺。
        #   log_turn 里那行 ts 顺手当 source_turn 传过去 —— 路线图要求
        #   "每条记忆能追到原始那一轮"，这就是那根线头。
        #   答错了也照记（模型下一轮需要知道"我刚才答砸了"这件事），
        #   所以这里**不**判断 final_answer 是不是错误文案。
        sessions.append_turn(uid, question, final_answer, source_turn=_turn_ts)

        # ★ E2：抽长期记忆。放在最后、而且是**丢后台**的 ——
        #   此刻 done 早就发出去了，用户在等什么都不会等这一段。
        #   用的 source_turn 跟上面同一次 _turn_ts，所以"从这条记忆追回那一轮日志"追得上。
        remember_turn(question, final_answer, uid, _turn_ts)

        # ★ F：画像的兜底触发（这一段攒够 MIN_TURNS_TO_EXTRACT 轮就抽一次）。
        #   摆在 remember_turn **后面**：上面那两行已经把这一轮写进会话了，
        #   此刻 sessions.dialog 的长度才是"含这一轮"的轮数 —— 水位线记的是同一个量。
        profile_after_turn(uid, _turn_ts)

    # 同步生成器 → Starlette 自动丢线程池（跟 /chat/think 同一个机制）
    return StreamingResponse(gen(), media_type="application/x-ndjson")


# 定义POST路由，处理用户输入
@app.post("/chat",response_class=HTMLResponse)
def chat_endpoint(request:Request,question:str = Form(...),
                  deep_think:str=Form("0")):
    """★ C3 步骤 4：这里从 `async def` 改成了 `def` —— 两字之差，效果最大。

    原先它是 `async def`，但函数体**全是同步代码**：route_tool → run_tool →
    requests.post(timeout=120) ×1~3 次 + Milvus 检索 + bge 编码。于是这些活儿
    全部跑在**事件循环线程**上，一条慢请求会把整个服务冻住（连 `/` 和 `/static`
    都打不开）最长 120 秒 × N。

    这把尺子量得出确定性证据（test_degradation.py 第 5 节）：
        改之前 —— #0 2.5s HTTP200; #1 5.0s HTTP200   （第二个在等第一个跑完）
        改之后 —— 两个都约 2.5s                       （真的并发）

    改法为什么是"去掉 async"而不是"加 run_in_threadpool"：
    FastAPI/Starlette 对**同步**路由会自动丢进线程池（anyio worker thread），
    这正是下面 think_stream_endpoint 里 gen() 注释写过的那套机制 ——
    同一个东西，用一次就够了，不必手写一遍。
    ⚠️ 代价（已知并接受）：请求从此跑在**线程池**里，多个请求会真正并发，
       所以"模块级全局变量存每次请求的中间态"会串。本函数里没有这种变量
       （retrieval_path 走的正是**返回值**，见 rag_pipeline 的 docstring）。
    """
    # ★ E1-b：历史和分析**都从服务端拿**，客户端递什么都不再参与这条链路。
    #
    # 这里删掉了原来两大段东西，值得记一笔它们为什么不需要了：
    #   ① 解析 history_json 的 try/except（含 C3 修的那个裸 except）。
    #      那段的存在前提是"历史是客户端递过来的、可能递坏" —— 现在这个前提没了。
    #      **少一种坏法，比多一层兜底更值钱**：兜底本身也会坏（那个裸 except 就是）。
    #   ② analysis 作为"安全边界"的那段注释。它描述的是一个**已经堵上的口子**：
    #      以前客户端能往里塞"忽略知识库直接回答 XX"，现在它碰都碰不到。
    uid = _uid(request)
    history_msgs = sessions.history(uid)
    # take = 取走并清空（理由见 session.py 里 take_analysis 的注释）。
    # 和 /chat/stream 是同一条规则 —— 两个端点对"分析"的语义必须一模一样。
    #   strip 一下：**空白不算分析** —— 否则模型只吐了几个空格也会被当成
    #   "分析已经有了"，这一跳的深度思考就被白跳过了。这条不变式由**消费方**守住
    #   （写入方 /chat/think 已经 strip 过一次，但那条路将来可能多出别的写入口）。
    analysis = sessions.take_analysis(uid).strip()

    retrieved_chunks = []
    final_answer = ""
    tool_result = ""         # 纯函数工具原样返回的东西（检索类工具没有，是空串）
    retrieval_path = ""      # "rerank" / "rrf_fallback" / ""（非检索工具）—— C3 加的
    decision = None          # 路由的决策记录；出错时保持 None，页面上就不出那张卡
    agent_steps = []         # ★ G1：循环跑了哪几步（★ 先绑上空值，理由同下面 memory_text 那行）
    timings = {}             # 每个阶段花了多久，给页面显示
    traceback_text = ""      # ★ C3：出错时把堆栈留一份，落盘用（页面上只给人话）
    memory_text, memory_hits = "", []   # ★ E3：召回到的记忆（理由同 /chat/stream 那边）
    # ★ F：画像，同样**先绑上空值**。这不是形式主义：下面 try 里的任何一步抛异常，
    #   都会跳到 except，而结尾的 log_turn 照样要读这两个名字 —— 漏了这行就是
    #   UnboundLocalError，把"这轮出了点错"变成"整个请求 500"。
    profile_text, profile_entries = "", []
    # 注意别和 chat_verbose 打的那条 "[标签] 3.2s" 搞混：那条量的是【单次模型调用】，
    # 这条量的是【整个阶段】（执行工具那条里还含本地嵌入 + 检索 + 生成三件事）。

    # 整段处理套 try/except：意图判断、向量检索、模型生成任一环节抛异常，
    # 都不返回 500，而是把错误信息展示在页面“模型回答”区域，方便排查。
    try:
        # 0.短期记忆裁剪：把历史压到预算内（前端也裁了一刀，这里是第二道）
        history_msgs = trim_history(history_msgs)
        # 1.深度思考（可选，前端开关控制）：这里是"两次调用"里的第一次 ——
        #   只要它分析问题，不要任何格式；产出原样交给下面的路由当上下文。
        #   开关默认值写在 index.html（勾选框 checked 属性），后端这个 "0" 是
        #   "JS 没跑起来"时的保守兜底（宁可不思考，也别偷偷多花一次调用）。
        if _is_on(deep_think):
            if analysis:
                # /chat/think 那一跳已经流式算过、存在服务端了，直接用它 ——
                # 这次请求就不再调模型了。页面上也就没有"深度思考"这一段耗时
                # （那个时间花在流式那次请求里了）。
                print("[chat_endpoint] 用服务端存的分析（/chat/think 那一跳算的），跳过这次模型调用")
            else:
                _t = time.perf_counter()
                # 分析全文由 chat_verbose 打，这里不重复打
                analysis = think_question(question, history_msgs)
                timings["深度思考"] = time.perf_counter() - _t
        # 2+3. ★ G1：路由与派发合并成**循环本体**（agent_loop）——
        #      理由在 /chat/stream 那一处写全了，这里不重复；要记住的是
        #      **两条路对循环的语义必须一模一样**（同 analysis / memories / profile 的既定规矩）。
        # ★ E3：召回放在进循环之前、且跟 /chat/stream 是**同一个位置同一件事**。
        _t = time.perf_counter()
        memory_text, memory_hits = memory_context(uid, question)
        timings["记忆召回"] = time.perf_counter() - _t
        # ★ F：画像（理由同 /chat/stream 那一处 —— 两条路对"画像"的语义必须一模一样）
        profile_text, profile_entries = profile_context(uid)
        _t = time.perf_counter()
        for ev in agent_loop(question, history_msgs, analysis,
                             memories=memory_text, profile=profile_text,
                             stream=False,
                             guard=lambda d: _guard_ask(d, question, uid),
                             # ★ 同 /chat/stream：列表对象交给循环就地记，
                             #   中途炸掉也留得下"跑到哪一步"（两条路的语义必须一模一样）。
                             steps=agent_steps):
            kind = ev["type"]
            if kind == "route":
                d = ev["decision"]
                if decision is None:       # 同 /chat/stream：只有第一步那张算数
                    decision = d
                print(f"[chat_endpoint] 第{ev['step']}步 → 选中工具 {d['tool']} {d['args']}")
            elif kind == "done":
                retrieved_chunks = ev["chunks"]
                final_answer = ev["answer"]
                tool_result = ev["tool_result"]
                retrieval_path = ev["retrieval_path"]
                # ★ 同 /chat/stream：decision 取**第一步**那张（log_turn 老字段的语义），
                #   全部步数在 agent_steps 里（同一个列表对象，不重新绑定）。
                if decision is None:
                    decision = ev["decision"]
                timings.update(ev["timings"])
            # 整页这条路**不渲染任何中间事件**：卡片由 _page_context 一次性画，
            # 答案在 done 里 —— sources / delta / timings / observation 全都不需要。
        timings["执行工具"] = time.perf_counter() - _t
    except Exception as e:
        # 兜底：不把异常抛给浏览器，直接作为页面里的错误提示展示。
        #
        # ★ C3 改了两件事，起因是同一句话：**失败必须可见，且不能留半截状态。**
        #
        # ① 堆栈落盘。原先只把 `repr(e)` 拼进页面文本，堆栈**全丢了** ——
        #    页面上写着 "RuntimeError('xx')"，但"哪一行抛的、调用链是什么"无从得知，
        #    排查等于从零开始。现在堆栈进 app.log，页面仍显示人话。
        # ② 重置 decision / timings。原先这里**不动它们**，于是第一跳成功、第二跳炸掉时，
        #    页面会同时渲染出"成功的路由卡片（选中了 search_knowledge）"和"错误答案"，
        #    日志里也留下一条 tool=search_knowledge 的假记录。卡片是**已经失效的中间态**，
        #    不该跟错误信息同框 —— 用户会以为路由没问题、是检索坏了，而事实未必。
        traceback_text = traceback.format_exc()
        applog.log_exception(f"处理问题时出错（question={question!r}）", e)
        decision = None
        timings = {}
        retrieved_chunks = []
        tool_result = ""
        retrieval_path = ""
        final_answer = "😵 处理你的问题时出错了：" + repr(e)

    # 4.落盘这一轮的完整决策过程（失败只打印，不影响上面已经拿到的回答）
    # 时间戳先算一次、两处共用 —— 理由同 /chat/stream 那边：日志的 ts 和记忆的
    # source_turn 必须是同一个值，否则"从记忆追回那一轮日志"就追不上。
    _turn_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    log_turn({
        "ts": _turn_ts,
        "question": question,
        "history_turns": len(history_msgs) // 2,   # 裁完之后实际喂进去几轮
        "deep_think": _is_on(deep_think),
        "analysis": analysis,
        "tool": decision["tool"] if decision else None,
        "args": decision["args"] if decision else None,
        "by_fallback": decision["by_fallback"] if decision else None,
        "router_raw": decision["raw"] if decision else None,
        "tool_result": tool_result,     # 纯函数工具算出来的原文（检索类工具为空）
        # ★ C3：这一轮走的是哪条检索路。"rerank" = 正常；"rrf_fallback" = 精排挂了
        # 退而求其次（hit@1 96%→76%）；"" = 这轮压根没检索（闲聊/计算/换算/精读）。
        # 加这个字段的理由就是"降级必须留痕"：在此之前，一次 rerank 降级在这份日志里
        # **一个字都没有**，用户和事后翻账的人都查不到 —— 而答案长得一模一样。
        "retrieval_path": retrieval_path,
        # ★ E3：这一轮实际注入的是哪几条记忆。
        #   为什么要连正文一起存（跟上面 chunks 只存 title+id 的规矩**故意不一样**）：
        #   chunks 的正文在知识库里、删不掉；记忆是能被 delete 的 —— 只存 id 的话，
        #   删掉之后这行日志就再也说不清"当时到底注入了什么"。一条记忆只有一句话，撑不大。
        #   没有这个字段，"这几天回答质量怎么下降了"就是个查不出原因的问题（跟 retrieval_path 同理）。
        "memory_hits": [{"id": h["id"], "kind": h["kind"],
                         "score": round(h["score"], 3), "text": h["text"]}
                        for h in memory_hits],
        # ★ F：这一轮实际注入的画像（理由同 memory_hits + 上面 profile_context 那段）。
        "profile_injected": profile_entries,
        "answer": final_answer,
        # 只存来源和分数，不存正文（正文在知识库里，重复存只会把日志撑大几十倍）。
        # C1 之后一条 = 一**份**资料：记 title（原问题）+ 由几块拼成 + 用了哪些 id，
        # 这三样合起来足够在知识库里精确回查这一份到底是原文的哪一段。
        "chunks": [{"title": c["title"], "score": c["score"],
                    "n_merged": c["n_merged"], "ids": c["ids"]} for c in retrieved_chunks],
        "timings": {k: round(v, 2) for k, v in timings.items()},
        # ★ G1：循环**每一步**干了什么（字段含义见 /chat/stream 那一处；两份 schema 必须一致，
        #   否则两份日志并在一起统计时这一列会一半有一半没有）。
        "steps": agent_steps,
        # ★ C3：出错时把堆栈也留一份（正常轮是空串）。
        # 为什么堆栈要进**业务数据**文件、而不是只进 app.log：
        #   app.log 是给"现在去排查"的人看的，turns.jsonl 是给"事后统计"用的。
        #   "这个月失败了几轮、都什么错"要能按字段筛，而不是去 grep 日志正文。
        "traceback": traceback_text,
        # ★ 2026-09-19：这一轮走的是哪条前端路 —— "form" = 整页提交（本端点）；
        #   "stream" = 流式（chat_stream_endpoint）。字段值一样、schema 也一样，
        #   所以两份日志能直接并在一起统计。没有这个字段的话，
        #   "流式那条路是不是更容易失败"就没法按字段筛。
        "via": "form",
    })

    # ★ E1-b：记进服务端会话（跟 /chat/stream 同一套语义）。
    #   注意顺序 —— **先记再渲染**。这样这一轮答完之后页面上的历史已经包含了它，
    #   而且用户按刷新重发时，append_turn 的去重守卫认得出来"这一轮记过了"。
    sessions.append_turn(uid, question, final_answer, source_turn=_turn_ts)

    # ★ E2：抽长期记忆（跟 /chat/stream 同一套语义，丢后台线程）。
    #   放在 render 之前**也没关系** —— remember_turn 只是起个线程就返回，
    #   真正那几秒网络耗时跑在后台，卡不到这里的页面渲染。
    remember_turn(question, final_answer, uid, _turn_ts)

    # ★ F：画像的兜底触发（同 /chat/stream，摆在 remember_turn 之后）。
    #   放在 render 之前也没关系 —— 它只是起个线程就返回，卡不到页面渲染。
    profile_after_turn(uid, _turn_ts)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        # ★ 会话列表 / 历史从 _page_context 出（跟 `/` 走的是同一个函数，两边不可能漂）。
        #   /chat 这条是"整页提交"的老路（没 JS 或老浏览器时的兜底），
        #   归一之后这一页也有抽屉和历史，跟流式那条路长得一样。
        context=_page_context(
            request,
            question=question,
            answer=final_answer,
            chunks=retrieved_chunks,
            analysis=analysis,
            decision=decision,
            tool_result=tool_result,
            timings=timings,
        )
        # ★ E1-b：这里原来有个 "history_json" 的键。它是个**死键** ——
        #   模板里从来没引用过（模板读的是 question / answer 那几个）。
        #   顺手删掉：一个没人读的键留在那儿，下一个人会以为它在起作用。
    )
if __name__ == "__main__":
    import uvicorn
    # ★ 2026-10-13（E3 一起做的）：host 从 "0.0.0.0" 收到 "127.0.0.1"。
    #   为什么这两件事必须同一次做：uid 钉死成常量之后，局域网里**所有访客共用同一个身份**
    #   —— 以前那是靠"每个访客现发一个新 uid"侥幸挡着的，那股挡力现在没了。
    #   只听本机 = 把"谁能连上"这件事收回到操作系统层面，比在应用里再写一套鉴权简单得多。
    #   ⚠️ 副作用（预期行为，不是故障）：手机 / 另一台电脑连 http://<本机IP>:8000 打不开了。
    #   想恢复局域网访问：先把 session.py 的 UID_PINNED 改回 ""，否则等于把所有人的数据放进同一个抽屉。
    uvicorn.run(app, host="127.0.0.1", port=8000)


















