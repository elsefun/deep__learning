# -*- coding: utf-8 -*-
"""
session.py —— E1：服务端会话（"谁在说话" + "他刚才说了什么"）。

【它解决什么问题】
服务端现在是**零状态**的：历史存在浏览器 sessionStorage 里，每轮用隐藏字段
history_json 回传。这条路能跑，但有三件事做不了 ——
  · 长期记忆（E2）：记忆**属于谁**？客户端自己报谁就是谁 = 谁都能读别人的；
  · 用户画像（F）  ：画像要注入 system prompt，客户端可控 = **提示词注入**；
  · Agent 多跳（G）：循环的中间状态必须放服务端，不能每轮往返浏览器。
三件事全卡在同一句话上：**服务端得先认得这个人**。

【两层身份，别混】
    uid —— 浏览器 cookie 里的长期标识（一年）。**认人**用的。
    sid —— 一段会话。★ 一个 uid 底下挂着**多段**（"新对话"就多一段，老段不丢）。
           cookie 里从来只有 uid，sid 是服务端自己排的。

为什么 cookie 不直接存 sid：
  · 点「新对话」时服务端自己换 sid 就行，浏览器不用动（前端零改动）；
  · uid 不随会话过期消失 → E2 的长期记忆天然有归属，不用另做一套身份。
  ★ 而且 uid 正好是路线图那句「多用户 / 登录：user_id **留接口**即可，不实现」
    说的那个接口位置 —— 单人时它就是一个随机生成后一直不变的常量。

【★ 2026-10-12：内存形状从「一段」改成「多段」】
  原来 self._s 只留**当前**那一段，旧段虽然躺在文件里、内存里却看不见
  （replay 时遇到 sid 对不上就把旧段整个丢掉）→ 于是**列不出来**，做不了会话列表。

  为什么内存里要留全部而不是每次去翻文件：
    · 读得比写多得多（每轮请求都要 history()），读必须走内存；
    · 单人 demo 的量级（几十段 × 十几轮）完全放得下，引索引反而多一个会错的东西。

【★ 2026-10-12：去掉 24 小时自动过期】
  原来是"24 小时没说话就当这段结束了"（惰性判断）。去掉了，理由是它**只删不保**：
  本地单人用，过期唯一的效果就是**用户自己的历史凭空消失**，而没有任何收益
  —— 没有多用户要靠它腾地方，也没有隐私要求逼它清。
  ⚠️ 代价是内存里攒的段只增不减。单人 demo 量级无所谓；真要上线得配一个
     "手动删除会话"的出口（现在**故意没有** —— 删了就追不回来，路线图要求留档）。

【存哪：内存 dict 是真源，logs/sessions.jsonl 是 append log】
  · 文件只在启动时 replay 一次重建内存，之后每次写入追加一行。
为什么一行一条消息，而不是"整个会话重写一遍"：
  · 追加天然不怕并发 —— 两个请求同时写，各 append 自己那一行，不会互相覆盖
    （重写就一定会有"后写的把先写的抹掉"）。
为什么不用 SQLite / Redis（路线图 E3 论证过同族问题）：
  · 几百条用不上索引，**引依赖 = 引故障面**；
  · Milvus-Lite 的单进程独占锁已经把项目坑过好几次，不想再引个要管锁的东西。

★ 本模块是**纯模块**：不 import main_web、不连 Milvus、不加载模型、不读环境变量。
  理由跟 context_builder.py / agent_tools.py 一样 —— Milvus-Lite 是单进程独占锁，
  **测试不能 import main_web**（import 那一下就连库）。所以"会话"这件事必须
  自己站得住，test_session.py 才能直接 `import session`，不起服务、不占锁。

尺子是 test_session.py（本文件不设 __main__ 自检：会话全是"跨调用"的性质，
塞进一个函数里自测反而绕远）。
"""
import json
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # ★ 项目根（本文件住在 core/ 里）
SESSIONS_PATH = ROOT / "logs" / "sessions.jsonl"

# cookie 的名字和有效期放这里，**不放 main_web.py** ——
# 种 cookie 的地方（那一个中间件）和以后读它的地方，必须用同一个字符串。
# 两处各写一个 "rag_uid" 就是等着漂移（C1 那句话）。
UID_COOKIE = "rag_uid"
UID_MAX_AGE = 3600 * 24 * 365      # 一年：uid 是"认人"的，不该跟着会话一起过期

# ★ 2026-10-13：uid **钉死**，不再从客户端取。
#   为什么非钉不可（根因，不是"清过 cookie"那么含糊）：**cookie 是按 host 分域的** ——
#   localhost:8000 / 127.0.0.1:8000 / 192.168.x.x:8000 在浏览器眼里是**三个站点、三个
#   cookie jar**，所以同一个浏览器光换个地址栏写法就会拿到三个不同的 uid。这是同源策略的
#   固有行为 —— 只要身份还由客户端递，就**永远**会漂。sessions.jsonl 里躺着 5 个 uid、
#   memory.jsonl 里那两条召不回来的孤儿记忆，都是这么来的。
#   单人本地 demo 认人没有第二个候选人 → 写成常量，这一整类漂移一次性消失。
#   ⚠️ 代价：局域网里**所有访客共用同一个身份** —— 所以 uvicorn 必须只听 127.0.0.1
#      （见 main_web.py 末尾）。这两条是一对，改一个不改另一个就是把口子敞开。
#   想恢复"每个访客一个身份"：改成 UID_PINNED = "" ，中间件自动退回旧行为（那才是多用户该待的地方）。
#
# ★ 为什么这个常量住在 session.py、不住 main_web.py：**两个调用方都不许 import main_web** ——
#   中间件（main_web）和迁移脚本（_migrate_uid.py）必须用**同一个字符串**，各写一份就是等着漂移；
#   而 import main_web 会加载模型 + 抢 Milvus 单进程锁，迁移脚本绝不能被它拖住。
UID_PINNED = "owner"

# 会话列表里那条标题截多长、空会话叫什么。
# ★ 为什么截：抽屉只有那么宽，不截会把整句提问撑成两行，几段下来就糊了。
TITLE_CHARS = 24
EMPTY_TITLE = "（新对话）"

# 一把全局锁，同时保护【内存 dict】和【文件追加】。
# 为什么用模块级而不是 self._lock：万一有人 new 出两个 store 指向同一个文件，
# 实例锁保护不了它们之间的竞争，而模块级锁天然管住。
_LOCK = threading.Lock()


# ============================================================
#  两个纯函数（不碰存储，单独拎出来才能喂各种边界）
# ============================================================
def pair_turns(msgs) -> list:
    """把一串 role/content 消息配成一轮一轮：[{"q": 问, "a": 答}, ...]。

    ★ 为什么要配：会话里存的是**一条条消息**（user / assistant 各一行），
      而页面渲染历史要的是**一轮一轮**（一个 .turn 里装两个气泡）。
      这个转换看着笨，但它是"存储形状"和"显示形状"的分界 —— 放这里，
      main_web 就只管把结果塞进模板，不用自己在循环里数奇偶。

    对不上的两种情况都**不丢**，宁可留个空的一半：
      · 尾部单个 user（答还没落盘 / 上次答到一半挂了）→ {"q": 那句, "a": ""}
      · 开头的 assistant（历史被截过 / 文件从中间坏的）→ {"q": "", "a": 那句}
    丢才是错的：用户明明说过那句话，界面上却当没发生。
    """
    out, pending = [], None
    for m in msgs:
        if m.get("role") == "user":
            if pending is not None:
                out.append({"q": pending, "a": ""})       # 上一问没等到答
            pending = m.get("content", "")
        else:
            out.append({"q": pending if pending is not None else "",
                        "a": m.get("content", "")})
            pending = None
    if pending is not None:
        out.append({"q": pending, "a": ""})
    return out


def _title(seg) -> str:
    """拿一段会话的标题 = 这段里**第一条用户提问**，压成一行、截断。

    为什么用第一句提问而不是最后一句：标题是"这段在聊什么"的锚，
    而第一句通常是这个话题的题眼（后面全是追问："那它的深度呢"）。
    为什么不用模型总结：每条都要一次模型调用，收益远不抵成本和不稳定。
    """
    for m in seg["msgs"]:
        if m.get("role") == "user":
            t = " ".join((m.get("content") or "").split())   # 换行/连空压成一个空格
            if not t:
                continue
            return t[:TITLE_CHARS] + "…" if len(t) > TITLE_CHARS else t
    return EMPTY_TITLE


def _when(ts: float) -> str:
    """时间戳 → 抽屉里那个短时间串（"10-12 14:59"）。

    ★ 在 Python 里格式化好再给模板：模板只该渲染，不该算（这个项目一以贯之）。
      而且要"本地时间" —— 日志里那一列也是本地时间，两边口径得一样。
    """
    try:
        return time.strftime("%m-%d %H:%M", time.localtime(float(ts)))
    except Exception:
        return ""


class SessionStore:
    def __init__(self, path=SESSIONS_PATH, clock=time.time):
        """
        :param path:  落盘位置（测试传临时文件）
        :param clock: 取"现在"的函数 —— 注入进来只为一件事：**时间要能拨**。
                      测"last_active 会不会回退""排序对不对"都得造出时间差，
                      真等一天不现实；而"直接改内部状态"会让测试跟实现细节焊死。
        """
        self.path = Path(path)
        self.clock = clock
        # {uid: {"current": sid,                       ← 当前这一段
        #        "sessions": {sid: {"last_active": float, "msgs": [...]}},
        #        "analysis": str}}                     ← 一轮之内的在制品（见 set_analysis）
        self._s = {}
        self._replay()

    # ---------------------------------------------------------------- 读盘
    def _replay(self):
        """启动时把 sessions.jsonl 读回来，重建内存里的会话。

        坏行直接跳过、不上抛 —— 半截文件（写一半断电了）不该让整个服务起不来。
        这跟 log_turn 是同一条规矩：**日志是副产品，不该把主流程拖下水**。
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue                    # 坏行：跳过，不打断 replay
                    self._apply(ev)
        except FileNotFoundError:
            pass                                    # 第一次跑，文件还不存在 —— 正常
        except Exception as e:
            print(f"[session] replay 失败，从空会话开始：{e!r}")

    def _apply(self, ev: dict):
        """把一行事件并进内存。（replay 专用；写路径不经过这里）

        ★ 每一行按**它自己的 sid** 归到那一段 —— 这一段是本次改造的核心。
          老代码遇到 sid 跟当前段对不上就"另起一段并丢掉旧的"，那样内存里永远
          只剩最后一段；现在**段段都留着**，会话列表才列得出来。
        """
        uid, sid = ev.get("uid"), ev.get("sid")
        if not uid or not sid:
            return                                  # 缺 uid/sid 的行 = 坏行
        ts = float(ev.get("ts") or 0.0)

        st = self._s.get(uid)
        if st is None:
            st = self._s[uid] = {"current": "", "sessions": {}, "analysis": ""}

        seg = st["sessions"].get(sid)
        if seg is None:
            seg = st["sessions"][sid] = {"last_active": ts, "msgs": []}
        # 文件里行序不保证严格递增（并发写），所以取 max 而不是直接覆盖
        seg["last_active"] = max(seg["last_active"], ts)

        if ev.get("event") == "new_session":
            # 换会话这件事必须留痕，否则重启后又回到旧会话了 —— 文件是唯一的真相
            st["current"] = sid
            return

        if ev.get("event") == "ask_user":
            # ★ 反问过几次 —— 只给"限量"用（见 take_ask）。
            #   注意它**不是一条消息**，绝不能长进 msgs：反问那一轮的话
            #   紧接着就会由 append_turn 存成一条真的 assistant 消息，
            #   这里再存一份的话，下一轮的上下文里同一句话会出现两次。
            seg["asks"] = seg.get("asks", 0) + 1
            st["current"] = sid
            return

        seg["msgs"].append({"role": ev.get("role", "user"),
                            "content": ev.get("content", ""),
                            "source_turn": ev.get("source_turn")})
        # 最后一行过谁，谁就是"当前" —— 追加顺序就是写入顺序
        st["current"] = sid

    def _write(self, ev: dict):
        """追加一行。任何失败只打印、不往外抛 —— 跟 log_turn 同一条规矩：
        落盘失败不该让用户这一轮问答挂掉。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[session] 落盘失败（不影响本次会话）：{e!r}")

    # ---------------------------------------------------------------- 内部
    def _st(self, uid):
        """拿 uid 头顶那个状态 dict（没有就**不建**，返回 None）。

        ⚠️ 调用前必须已经持有 _LOCK。
        """
        return self._s.get(uid)

    def _seg(self, uid, sid=None):
        """拿 uid 下的**某一段**；sid=None → 当前那一段。拿不到返回 None。

        ★ 六个地方都要干这件事（ensure / history / dialog / append / append_turn / select），
          各写一遍就是 C1 那句「两份实现必然漂移」—— 所以只留这一处。

        ⚠️ 调用前必须已经持有 _LOCK。
        """
        st = self._st(uid)
        if st is None:
            return None
        sid = sid or st.get("current")
        if not sid:
            return None
        return st["sessions"].get(sid)

    def _ensure_st(self, uid):
        """拿 uid 的状态 dict，没有就建一个空壳。**只建 uid，不建会话段。**

        ★ 为什么不顺手开一段：开段这件事要写文件（留痕），是**有副作用**的，
          只能由 ensure / append / new_session 那三个明确的地方发起。
          这里只解决"字典里没有这个 uid"这个纯数据结构问题。
        ⚠️ 调用前必须已经持有 _LOCK。
        """
        st = self._s.get(uid)
        if st is None:
            st = self._s[uid] = {"current": "", "sessions": {}, "analysis": ""}
        return st

    # ---------------------------------------------------------------- 对外
    def ensure(self, uid) -> str:
        """拿到这个 uid **当前**的 sid；一段都没有就当场开一段。

        ⚠️ 这里**故意不刷新 last_active** —— "活跃"的定义是【说话】，不是【打开页面】。
        否则用户开着标签页挂一天，第二天回来 last_active 还是"今天"，
        会话列表里的排序就全乱了（排的是"最近说过话"，不是"最近看过"）。

        ★ 2026-10-12 起不再有过期判断：旧的段**永远**还是当前那段，
          直到用户自己点「新对话」。见文件头的「去掉 24 小时自动过期」。
        """
        now = self.clock()
        with _LOCK:
            st = self._ensure_st(uid)
            sid = st.get("current")
            if sid and sid in st["sessions"]:
                return sid
            sid = uuid.uuid4().hex
            st["sessions"][sid] = {"last_active": now, "msgs": [], "asks": 0}
            st["current"] = sid
            self._write({"ts": now, "uid": uid, "sid": sid, "event": "new_session"})
            return sid

    def current_sid(self, uid) -> str:
        """当前那一段的 sid；没有就 ""（**不开新段** —— 看一眼不算说话，同 ensure）。

        ★ 为什么单独开一个方法，而不是让调用方 `list_sessions` 再筛 `current`：
          `list_sessions` 是给**显示**用的 —— 它给每一段算一次 `_title`（截字符串）、
          建一个 dict。而 F 阶段每一轮问答都要问一次"我现在在哪一段"，
          为一个只看当前段的问题付 N 段的排版钱，是白花。
        """
        with _LOCK:
            st = self._s.get(uid)
            if st is None:
                return ""
            sid = st.get("current") or ""
            return sid if sid in st["sessions"] else ""

    def take_ask(self, uid, limit=1) -> bool:
        """要一次「反问用户」的额度：**还有就扣掉一个并返回 True**，没有了返回 False。

        ★ 为什么是"扣额度"而不是"先读一个数、再自己去加一"：
          判断和使用必须是**一次原子操作**。分成两步的话，用户连点两下发送，
          两个请求会各读到"还剩 1 次"，然后**都**反问了 —— 这就是 TOCTOU。
          memory_store 把去重塞进锁里是同一条理由。

        ★ 为什么要落盘（而不是内存里加个裸字段）：这个 store 的全部设计是
          「内存状态 = 文件重放」（见 _apply），重启后内存是从文件重建的。
          只加内存字段的话，重启就清零 —— 方向倒是安全的（最多多问一次），
          但"一段会话最多反问一次"这条不变式在文件里就**查不到证据**了，
          以后也没法从 sessions.jsonl 上量"这条路到底走得多频繁"。

        ★ 为什么没有额度时**不写盘**：写一行"想反问但没额度"用处不大，
          而且那一轮的降级已经由 main_web 记进 app.log 了（那边才知道前因后果）。

        :param limit: 一段会话的额度。0 或负数 = 直接关掉这个工具。
        """
        if limit <= 0:
            return False
        with _LOCK:
            st = self._st(uid)
            seg = self._seg(uid) if st else None
            if seg is None:
                return False        # 还没有会话段 = 这轮不可能是"接着上一轮说"
            if seg.get("asks", 0) >= limit:
                return False
            seg["asks"] = seg.get("asks", 0) + 1
            self._write({"ts": self.clock(), "uid": uid,
                         "sid": st.get("current"), "event": "ask_user"})
            return True

    def list_sessions(self, uid, limit=50) -> list:
        """会话列表：这个 uid 底下的每一段，**按最近说过话的时间倒序**。

        形状：[{"sid", "title", "when", "n_msgs", "current"}, ...]

        ★ 顺序为什么这么排：用户想找的是"我上次在聊的那个"，那永远是最近说过话的
          那一段。跟 ChatGPT 一致。
        ★ 当前那一段不强制排到最前 —— 用户切到一段老会话去看、但**没说话**时，
          它的 last_active 没变，列表不该因为"点了一下"就跳位置
          （跳了反而找不着刚才那条）。当前段靠 `current` 这个标记高亮，不靠位置。

        :param limit: 只截**显示**，内存和文件里全都留着。单人 demo 攒几十段就顶天了，
                      截一下纯粹是防模板渲染出一屏没用的东西。
        """
        with _LOCK:
            st = self._st(uid)
            if st is None:
                return []
            cur = st.get("current")
            rows = sorted(st["sessions"].items(),
                          key=lambda kv: kv[1]["last_active"], reverse=True)
            return [{"sid": sid,
                     "title": _title(seg),
                     "when": _when(seg["last_active"]),
                     "n_msgs": len(seg["msgs"]),
                     "current": (sid == cur)}
                    for sid, seg in rows[:limit]]

    def history(self, uid, sid=None) -> list:
        """某一段会话的消息，形状 [{"role","content"}, ...]。sid=None → 当前那一段。

        ★ 只给两个键，**不多给** source_turn（虽然内部存着）。
        因为这些 dict 会被直接塞进发给模型的 messages —— 多一个自定义键，
        云端随时可能 400（main_web.py 里 log_turn 那段注释踩过同一个坑）。
        要溯源就去读 logs/sessions.jsonl，别从这里漏出去。

        返回**副本**：调用方拿到后随手 append/改，不该动到内存里的真身。
        """
        with _LOCK:
            seg = self._seg(uid, sid)
            if seg is None:
                return []
            return [{"role": m["role"], "content": m["content"]} for m in seg["msgs"]]

    def dialog(self, uid, sid=None) -> list:
        """某一段会话的**一轮一轮**版本（[{"q","a"}, ...]），给页面渲染历史用。

        跟 history() 的分工：history() 是**喂模型**的（一条条消息，形状要干净），
        dialog() 是**喂模板**的（一轮轮，形状要对得上界面）。两个读者，
        两种形状 —— 所以是两个方法，而不是让模板自己去数奇偶。
        """
        with _LOCK:
            seg = self._seg(uid, sid)
            msgs = list(seg["msgs"]) if seg is not None else []
        return pair_turns(msgs)

    def append(self, uid, role, content, source_turn=None) -> None:
        """记一条消息，并把这段会话标成"刚活跃过"。写的是**当前**那一段。

        :param source_turn: 溯源用 —— 一般是 logs/turns.jsonl 那一行的时间戳。
                            路线图「共同风险」第 3 条要求"一切可查可删，
                            每条记忆能追到原始那一轮"，这个字段就是那根线头。
        """
        now = self.clock()
        with _LOCK:
            st = self._ensure_st(uid)
            sid = st.get("current")
            seg = st["sessions"].get(sid) if sid else None
            if seg is None:                         # 没人 ensure 过就直接写 = 隐式开一段
                sid = uuid.uuid4().hex
                seg = st["sessions"][sid] = {"last_active": now, "msgs": []}
                st["current"] = sid
                self._write({"ts": now, "uid": uid, "sid": sid, "event": "new_session"})
            seg["msgs"].append({"role": role, "content": content, "source_turn": source_turn})
            seg["last_active"] = now
            self._write({"ts": now, "uid": uid, "sid": sid,
                         "role": role, "content": content, "source_turn": source_turn})

    def append_turn(self, uid, question, answer, source_turn=None) -> bool:
        """记一整轮问答（user 一条 + assistant 一条）。返回"真记了"还是"跳过了"。

        ★ 为什么要 `question` 而不用现成的 append 调两次：**去重守卫**。

        `/chat` 是 POST。用户在结果页按一下刷新，浏览器会把请求**原样重发**一遍
        （就是那个"确认重新提交表单"的弹窗）。服务端这边要是照记，同一轮就进了两次，
        模型下一轮会看到自己复读过一遍同样的话。

        守卫的判据：**当前这一段会话里最后一条 user 消息，跟这次问的一不一样** ——
        一样就说明这一轮已经记过了，直接跳过。

        ⚠️ 代价：用户连着问两遍一模一样的原话时，第二遍不记。可以接受。
        ⚠️ 守卫只看**当前那一段**：换到别的会话里去问同一句话，是**该记**的
          —— 那是另一段对话里的新问题，不是重发。
        """
        with _LOCK:
            seg = self._seg(uid)
            if seg is not None:
                for m in reversed(seg["msgs"]):
                    if m["role"] == "user":
                        if m["content"] == question:
                            return False        # 这一轮记过了
                        break
        # ⚠️ 出了 with 再调 append —— _LOCK 不是可重入锁，在锁里再拿一次会死锁
        self.append(uid, "user", question, source_turn)
        self.append(uid, "assistant", answer, source_turn)
        return True

    def select(self, uid, sid) -> bool:
        """把"当前这一段"挪到**已经存在**的某一段上。挪成功返回 True。

        ★ 这是客户端唯一能影响会话的地方（表单里带一个 sid 过来），所以**必须校验归属**：
          sid 不属于这个 uid 就返回 False、**一个字节都不改**。
          不校验的话，客户端传谁的 sid 就能读到谁的对话 —— 那正是 E1 存在的理由。
        ★ **不刷新 last_active** —— 同 ensure：看一眼不算说话。

        为什么"切过去"就够了、不用把 sid 存到哪儿：之后所有 history / append 读写的
        都是 `current`，所以 `/chat` 那三个端点**一行都不用改**。
        """
        with _LOCK:
            st = self._st(uid)
            if st is None or sid not in st["sessions"]:
                return False
            st["current"] = sid
            return True

    def new_session(self, uid) -> str:
        """「新对话」按钮：另起一段并把它设为当前，**uid 不变**。

        ★ 老段**不再被丢掉**了（本次改造的关键）：它留在 sessions 里，
          所以会话列表里还看得见、还能点回去。"新对话"的意思是"再开一段"，
          不是"把前面那段删了"。
        老段的消息也一直留在文件里（留档、可追）—— 这也是为什么它只清内存不删文件。
        """
        now = self.clock()
        with _LOCK:
            st = self._ensure_st(uid)
            sid = uuid.uuid4().hex
            st["sessions"][sid] = {"last_active": now, "msgs": [], "asks": 0}
            st["current"] = sid
            self._write({"ts": now, "uid": uid, "sid": sid, "event": "new_session"})
            return sid

    def set_analysis(self, uid, text) -> None:
        """暂存这一轮的"前置分析"（/chat/think 算完放这儿，/chat 取走用）。

        ★ 为什么放服务端：它原来是客户端用隐藏字段传回来的 —— 客户端能控制的东西
        进了系统提示词，就是**提示词注入**（能往里塞"忽略知识库直接回答 XX"）。
        放到服务端之后，客户端连碰都碰不到。

        ★ 为什么**只存内存、不进 sessions.jsonl**：它是一轮之内的在制品，
        不是留档。这一轮用完就该没，写进文件反而会留下一堆没人看得懂的死数据。
        （服务重启丢了怎么办？不会怎样 —— /chat 那边一看没有，自己算一遍，就是老行为。）

        ★ 为什么挂在 **uid** 上而不是某一段会话上：它活不过一轮（set 完紧接着 take
          就清空），一轮之内不会换会话，挂哪层都一样；挂 uid 层可以少传一次 sid。
        """
        with _LOCK:
            st = self._st(uid)
            if st is not None:
                st["analysis"] = text

    def take_analysis(self, uid) -> str:
        """取走并**清空**这一轮的分析。

        ★ 必须"取走"而不是"读一下"：它只属于紧跟着的那一轮。
        要是留着不清，用户下一次点"发送"时会把上一轮的分析又用一遍 ——
        模型拿着一份答非所问的分析去路由，还查不出来为什么。
        """
        with _LOCK:
            st = self._st(uid)
            if st is None:
                return ""
            text = st.get("analysis", "") or ""
            st["analysis"] = ""
            return text
