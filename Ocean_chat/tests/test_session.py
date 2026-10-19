# -*- coding: utf-8 -*-
"""
服务端会话的尺子 —— E1（会话）+ 2026-10-12 的「会话列表 / 切换」。

    ../venv/Scripts/python.exe -X utf8 test_session.py

★ 跟 test_degradation.py 同一副形状：自制顺序脚本 + **二值断言** + 退出码。
    0 = 全过，1 = 有失败（可以当门禁用）
  ⚠️ **不学 test_agent_plumbing.py 的结尾** —— 它只 print 汇总、不 sys.exit，
     退出码永远是 0（test_degradation.py:20-21 点名批评过这个"历史遗留，别学"）。
  ★ 跟 eval_generation.py 的区别：那边是 LLM 裁判、会抖；这里**不需要模型、
    不需要网络、不需要 Milvus 锁**，几秒出结果。会话的正确性是纯逻辑，
    用模型判它是自找麻烦。

为什么能直接 `import session`：session.py 是纯模块（不 import main_web、
不连库、不加载模型）。Milvus-Lite 是单进程独占锁，import main_web 那一下就会
跟开着的网页打架 —— 所以会话这件事被特意剥出来单独站得住。

★ 2026-10-12 的两处改动：
  · 第 3 节**反转**了：24 小时自动过期去掉了，现在钉的是"拨一年也不换会话"。
  · 原来的第 8 节（drop_expired）**整节删掉** —— 那个方法本身没了。
  · 新增第 10~13 节：list_sessions / select / dialog / 重启后多段都在。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import json
import sys
import tempfile
import threading
from pathlib import Path

from core.session import SessionStore, EMPTY_TITLE, TITLE_CHARS, pair_turns

fails = []


def _safe(text) -> str:
    """打印前压成 GBK 能显示的样子 —— 中文 Windows 控制台是 GBK，
    断言失败时 extra 里可能带非 GBK 字符，直接 print 会抛 UnicodeEncodeError，
    把「测试失败」变成「测试崩了」。"""
    return str(text).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


class Clock:
    """可拨的表。会话里凡是"跟时间有关"的约束（last_active 会不会被误动、
    列表排序对不对）都只能靠拨表测，真等一天不现实。"""

    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


def _lines(path):
    """读回文件里所有能解析的行（跳过坏行）。"""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def _la(store, uid, sid=None):
    """读某一段的 last_active。

    ★ 这是整个尺子里**唯一**碰私有的地方，故意的：last_active 不是"给外面看的
      数据"（前端拿的是格式化好的 when），只在排序和这条断言里出现。
      为了测它专门往公开 API 上长一个方法，等于让实现细节拖着一个 API 走。
    """
    st = store._s[uid]
    return st["sessions"][sid or st["current"]]["last_active"]


print("=" * 60)
print("E1 服务端会话（含 2026-10-12 的列表 / 切换）")
print("=" * 60)

tmp = tempfile.TemporaryDirectory()
BASE = Path(tmp.name)


# ---------------------------------------------------------------- 1. 两个 uid 互不串
# 这是路线图 E1 点名写下的验收项："造两个 session 各说 3 轮，互不串"。
# 串号是这类代码最要命的 bug，而且它**不报错** —— 只是把别人的上下文喂给了你。
p1 = BASE / "s1.jsonl"
s1 = SessionStore(path=p1)
for i in range(3):
    s1.append("uid_A", "user", f"A 的第{i}问")
    s1.append("uid_A", "assistant", f"A 的第{i}答")
    s1.append("uid_B", "user", f"B 的第{i}问")
    s1.append("uid_B", "assistant", f"B 的第{i}答")

ha, hb = s1.history("uid_A"), s1.history("uid_B")
check("A 有 6 条（3 轮）", len(ha) == 6, f"got={len(ha)}")
check("B 有 6 条（3 轮）", len(hb) == 6, f"got={len(hb)}")
check("A 的历史里一条 B 都没有",
      all("B 的" not in m["content"] for m in ha),
      _safe([m["content"] for m in ha]))
check("B 的历史里一条 A 都没有",
      all("A 的" not in m["content"] for m in hb),
      _safe([m["content"] for m in hb]))
check("两个 uid 拿到的 sid 不同",
      s1.ensure("uid_A") != s1.ensure("uid_B"),
      f"{s1.ensure('uid_A')} vs {s1.ensure('uid_B')}")
check("history() 只给 role/content 两个键（多一个键就可能让云端 400）",
      all(set(m) == {"role", "content"} for m in ha),
      _safe(sorted(set().union(*[set(m) for m in ha]))))
check("★ 列表也分家：A 的列表里只有 A 的段",
      len(s1.list_sessions("uid_A")) == 1 and len(s1.list_sessions("uid_B")) == 1,
      _safe([len(s1.list_sessions("uid_A")), len(s1.list_sessions("uid_B"))]))


# ---------------------------------------------------------------- 2. 同一 uid 反复 ensure 不换会话
# 防的是"每个请求都开一段新会话" —— 那样历史永远只有最后一条，等于没做。
s2 = SessionStore(path=BASE / "s2.jsonl")
a1, a2, a3 = s2.ensure("u"), s2.ensure("u"), s2.ensure("u")
check("同一个 uid 连问三次拿到同一个 sid", a1 == a2 == a3, f"{a1} / {a2} / {a3}")
s2.append("u", "user", "说一句")
la = _la(s2, "u")                       # 先取说话那一刻，再 ensure —— 才测得出"它有没有动"
for _ in range(3):
    s2.ensure("u")
check("ensure() 自己不会刷新 last_active（活跃 = 说话，不是打开页面）",
      _la(s2, "u") == la, "ensure 动了 last_active")


# ---------------------------------------------------------------- 3. ★ 不再有过期
# ★ 2026-10-12：24 小时自动过期**去掉了**，这一节就是把这个决定钉在纸上。
#   防的是"哪天有人觉得'会话该过期'挺合理，又给加回来" —— 本地单人用，
#   过期唯一的效果就是**用户自己的历史凭空消失**，没有任何收益。
#   （原来是"拨 25 小时 → 换新会话"，现在反过来："拨一年也不换"。）
c3 = Clock()
s3 = SessionStore(path=BASE / "s3.jsonl", clock=c3)
sid_old = s3.ensure("u")
s3.append("u", "user", "很久很久以前说的话")
c3.advance(365 * 24 * 3600)                            # 拨一整年
check("★ 拨一年之后还是同一段会话（没有过期这回事了）",
      s3.ensure("u") == sid_old, f"{sid_old} / {s3.ensure('u')}")
check("★ 拨一年之后历史还在（旧上下文没有凭空消失）",
      [m["content"] for m in s3.history("u")] == ["很久很久以前说的话"],
      _safe(s3.history("u")))
check("★ 拨一年之后它还在会话列表里（没被当成死数据清掉）",
      len(s3.list_sessions("u")) == 1, _safe(s3.list_sessions("u")))


# ---------------------------------------------------------------- 4. 「新对话」语义
# ⚠️ 这一段**必须拨表**（用 Clock），不能靠真钟：
#   Windows 上 time.time() 的粒度约 15 毫秒，而 append 和 new_session 挨着调，
#   两次拿到的很可能是**同一个**时间戳 → 排序退化成"看字典插入顺序"，断言变成碰运气。
#   （这条是实测撞出来的：不拨表时这条断言会红，而且红得毫无信息量。）
c4 = Clock()
s4 = SessionStore(path=BASE / "s4.jsonl", clock=c4)
sid_a = s4.ensure("u")
s4.append("u", "user", "老会话里的问题")
c4.advance(60)
sid_b = s4.new_session("u")
check("new_session() 换了 sid", sid_b != sid_a, f"{sid_a} / {sid_b}")
check("uid 不变（认人的那层不受影响）", s4.ensure("u") == sid_b)
check("新会话的 history() 是空的", s4.history("u") == [], _safe(s4.history("u")))
check("老会话的消息**仍在文件里**（留档，只是不再是「当前这段」）",
      any(e.get("content") == "老会话里的问题" and e.get("sid") == sid_a
          for e in _lines(BASE / "s4.jsonl")),
      _safe(_lines(BASE / "s4.jsonl")))
# ★ 2026-10-12 新增：老段不光在文件里，**内存里也还在** —— 会话列表才列得出来。
#   改造前这里做不到（replay/切段会把旧段丢掉），所以是条新能力，必须钉住。
check("★ 老会话**在内存里也还在**（会话列表能列出来、能点回去）",
      [d["sid"] for d in s4.list_sessions("u")] == [sid_b, sid_a],
      _safe(s4.list_sessions("u")))
check("★ 而且老段的内容还读得回来（不是只剩个空壳）",
      [m["content"] for m in s4.history("u", sid_a)] == ["老会话里的问题"],
      _safe(s4.history("u", sid_a)))


# ---------------------------------------------------------------- 5. 重启不丢（replay 重建）
# 内存 dict 是真源，但进程会死。新起一个 store 读同一个文件 = 模拟重启。
p5 = BASE / "s5.jsonl"
s5 = SessionStore(path=p5)
s5.append("u", "user", "第一问")
s5.append("u", "assistant", "第一答")
s5.append("u", "user", "第二问")
sid5 = s5.ensure("u")
c5 = Clock()
s5b = SessionStore(path=p5, clock=c5)                  # 新实例 = 重启
check("重启后历史条数一致", len(s5b.history("u")) == 3, _safe(s5b.history("u")))
check("重启后内容一致",
      [m["content"] for m in s5b.history("u")] == ["第一问", "第一答", "第二问"],
      _safe(s5b.history("u")))
check("重启后 sid 还是原来那个（没被当成新会话）", s5b.ensure("u") == sid5,
      f"{sid5} vs {s5b.ensure('u')}")


# ---------------------------------------------------------------- 6. 并发写不丢
# 端点是跑在线程池里的（C3 把 async def 改成 def 之后真并发）。
# 参照实测：SQLite 并发 CREATE TABLE 有 1/20 概率挂 —— jsonl 的同类风险是并发 append。
p6 = BASE / "s6.jsonl"
s6 = SessionStore(path=p6)
N_THREADS, PER_THREAD = 8, 50


def _hammer(tid):
    for i in range(PER_THREAD):
        s6.append(f"uid_{tid}", "user", f"{tid}-{i}")


ts = [threading.Thread(target=_hammer, args=(t,)) for t in range(N_THREADS)]
for t in ts:
    t.start()
for t in ts:
    t.join()

check(f"并发写：每个 uid 各 {PER_THREAD} 条，一条不丢",
      all(len(s6.history(f"uid_{t}")) == PER_THREAD for t in range(N_THREADS)),
      _safe({t: len(s6.history(f"uid_{t}")) for t in range(N_THREADS)}))
check("并发写：uid 之间仍然互不串",
      all(all(m["content"].startswith(f"{t}-") for m in s6.history(f"uid_{t}"))
          for t in range(N_THREADS)))
check(f"并发写：文件行数 = {N_THREADS * PER_THREAD}（没有交错写坏行）",
      len(_lines(p6)) == N_THREADS * PER_THREAD + N_THREADS,   # +每个 uid 的 new_session 标记行
      f"got={len(_lines(p6))}")


# ---------------------------------------------------------------- 7. 坏文件不该让服务起不来
p7 = BASE / "s7.jsonl"
check("文件不存在也能构造", SessionStore(path=p7).history("u") == [])

# 故意写坏：一个半截 JSON、一个缺字段、一个空行，中间夹一条好行
p7.write_text('{"uid": "u", "sid": "s", "role": "user", "cont\n'
              '\n'
              '{"uid": "u", "sid": "s", "role": "user", "content": "活下来的那条"}\n'
              '{"broken": true}\n',
              encoding="utf-8")
s7 = SessionStore(path=p7)
check("坏行被跳过，好行照读",
      [m["content"] for m in s7.history("u")] == ["活下来的那条"],
      _safe(s7.history("u")))


# ---------------------------------------------------------------- 8. append_turn（含去重守卫）
# 去重守卫防的是：/chat 是 POST，用户在结果页按刷新 → 请求被原样重发 →
# 同一轮进两次 → 模型下一轮看见自己复读过一遍。
s8 = SessionStore(path=BASE / "s8.jsonl")
s8.ensure("u")
check("append_turn 一次记两条（user + assistant）",
      s8.append_turn("u", "温跃层是什么", "温跃层是…") and len(s8.history("u")) == 2)

# 守卫要防的**就是这个形状**：上一条 user 跟这次问的一模一样 = 请求被重发了
check("★ 同一轮被重发（刷新结果页）：第二遍不记",
      s8.append_turn("u", "温跃层是什么", "又答一遍") is False and len(s8.history("u")) == 2)
check("被跳过的那一轮**一个字都没写进文件**（不是记了再删）",
      sum(1 for e in _lines(BASE / "s8.jsonl") if e.get("content") == "又答一遍") == 0)

# 守卫的**边界**（老实钉住，免得以后有人以为它管得更多）：
# 中间隔了别的问答之后，再问同一句话——只看"紧邻的上一条"，认不出，会照记。
# 这是可接受的：那种情况**确实**是新问了一遍，不是重发。
s8.append_turn("u", "那它的深度呢", "大约 1000 米…")
check("隔了一轮之后再问同一句，照记（守卫只管紧邻的那一条）",
      s8.append_turn("u", "温跃层是什么", "第二次答") is True and len(s8.history("u")) == 6)
# ★ 2026-10-12 新增的边界：守卫只看**当前那一段**。换到别的会话里问同一句话，
#   是另一段对话里的新问题，**该记** —— 认成"重发"才是错的。
s8.new_session("u")
check("★ 换一段会话之后问同一句话，照记（那不是重发，是另一段对话）",
      s8.append_turn("u", "温跃层是什么", "新会话里又问一遍") is True)


# ---------------------------------------------------------------- 9. 分析暂存（set/take）
# 为什么"取走即清空"必须钉住：留着不清，下一轮就会拿着上一轮的分析去路由，
# 而且**症状是模型答非所问、日志里一切正常**，查都查不出来。
s9 = SessionStore(path=BASE / "s9.jsonl")
s9.ensure("u")
check("没设过就取，返回空串不崩", s9.take_analysis("u") == "")
s9.set_analysis("u", "这是这一轮的分析")
check("设了能取到", s9.take_analysis("u") == "这是这一轮的分析")
check("★ 取走就清空：第二次取是空的（不这么干就会串到下一轮）",
      s9.take_analysis("u") == "")
s9.set_analysis("u", "第二轮的分析")
check("清空之后还能再设新的", s9.take_analysis("u") == "第二轮的分析")
# 没人 ensure 过就 set：不该凭空造一个会话出来（那会让"第一次访问"多一条脏数据）
s9.set_analysis("从没来过的uid", "x")
check("对没 ensure 过的 uid 设分析，不凭空建会话",
      s9.history("从没来过的uid") == [] and s9.take_analysis("从没来过的uid") == "")


# ---------------------------------------------------------------- 10. list_sessions（会话列表）
c10 = Clock()
s10 = SessionStore(path=BASE / "s10.jsonl", clock=c10)
check("从没来过的 uid：列表是空表，不崩", s10.list_sessions("从没来过") == [])

s10.append("u", "user", "第一段的第一句话是什么来着")
s10.append("u", "assistant", "……")
sid_first = s10.ensure("u")                       # ★ 先拿下 sid，new_session 之后就换人了
c10.advance(60)
sid_second = s10.new_session("u")
s10.append("u", "user", "第二段的问题")
s10.append("u", "assistant", "……")

lst = s10.list_sessions("u")
check("两段都列出来了", len(lst) == 2, _safe(lst))
check("按最近说话时间**倒序**（新的在前 —— 用户找的是「上次在聊的那个」）",
      [d["sid"] for d in lst] == [sid_second, sid_first], _safe([d["sid"] for d in lst]))
check("标题 = 那一段的**第一句**用户提问（不是最后一句）",
      [d["title"] for d in lst] == ["第二段的问题", "第一段的第一句话是什么来着"],
      _safe([d["title"] for d in lst]))
check("current 只标在当前那一段上",
      [d["current"] for d in lst] == [True, False], _safe([d["current"] for d in lst]))
check("n_msgs 数的是**那一段自己的**条数，不是全部",
      [d["n_msgs"] for d in lst] == [2, 2], _safe([d["n_msgs"] for d in lst]))
check("每段都带一个格式化好的时间串（模板只渲染，不算数）",
      all(d["when"] for d in lst), _safe([d["when"] for d in lst]))

# 空会话（刚点了「新对话」，还没说话）
s10b = SessionStore(path=BASE / "s10b.jsonl")
s10b.new_session("u")
check(f"空会话的标题是「{EMPTY_TITLE}」",
      s10b.list_sessions("u")[0]["title"] == EMPTY_TITLE,
      _safe(s10b.list_sessions("u")))

# 标题的两种压法
s10c = SessionStore(path=BASE / "s10c.jsonl")
s10c.append("u", "user", "啊" * 100)
check(f"超长提问截到 {TITLE_CHARS} 字 + 省略号（抽屉只有那么宽）",
      s10c.list_sessions("u")[0]["title"] == "啊" * TITLE_CHARS + "…",
      _safe(s10c.list_sessions("u")[0]["title"]))
s10d = SessionStore(path=BASE / "s10d.jsonl")
s10d.append("u", "user", "第一行\n第二行")
check("标题里的换行被压成空格（不然一条就把抽屉撑成两行）",
      s10d.list_sessions("u")[0]["title"] == "第一行 第二行",
      _safe(s10d.list_sessions("u")[0]["title"]))

# limit 只截**显示**
s10e = SessionStore(path=BASE / "s10e.jsonl")
for i in range(5):
    s10e.new_session("u")
check("limit 只截显示条数（内存和文件里一条不少）",
      len(s10e.list_sessions("u", limit=2)) == 2
      and len(s10e.list_sessions("u")) == 5,
      _safe(len(s10e.list_sessions("u"))))


# ---------------------------------------------------------------- 11. select（切换会话）
c11 = Clock()
s11 = SessionStore(path=BASE / "s11.jsonl", clock=c11)
s11.append("u", "user", "老段的话")
old_sid = s11.ensure("u")
c11.advance(60)
new_sid = s11.new_session("u")
s11.append("u", "user", "新段的话")

check("切之前读到的是当前那一段",
      [m["content"] for m in s11.history("u")] == ["新段的话"],
      _safe(s11.history("u")))
check("select 成功返回 True", s11.select("u", old_sid) is True)
check("★ 切过去之后 history() 读到的是**老段**的话",
      [m["content"] for m in s11.history("u")] == ["老段的话"],
      _safe(s11.history("u")))
check("★ 切过去之后 dialog() 跟着走（两个读口子看的是同一段）",
      s11.dialog("u") == [{"q": "老段的话", "a": ""}], _safe(s11.dialog("u")))

# ★ 归属校验 —— 这是客户端唯一能影响会话的地方（表单带一个 sid 过来），
#   不校验就是"传谁的 sid 读谁的对话"，那正是 E1 存在的理由。
check("★ 归属校验：sid 不属于这个 uid → 返回 False",
      s11.select("u", "ffffffffffffffff") is False)
check("★ 别人的 sid 也切不过去（不是「存在就能切」）",
      s11.select("另一个人", old_sid) is False)
check("★ 而且失败时**当前段一个字节都没动**",
      [m["content"] for m in s11.history("u")] == ["老段的话"],
      _safe(s11.history("u")))

# ★ 看一眼 ≠ 说话：select 不能刷 last_active，否则列表顺序会因为"点了一下"就跳
check("★ select 不刷新 last_active：列表顺序一动不动（看一眼 ≠ 说话）",
      [d["sid"] for d in s11.list_sessions("u")] == [new_sid, old_sid],
      _safe([d["sid"] for d in s11.list_sessions("u")]))

# ★ 切完之后**接着聊**：新消息要落在那一段里（用户选的交互就是"接着聊"）
c11.advance(60)
s11.append("u", "user", "接着老段问的")
check("★ 切过去之后新消息落在**那一段**（不是原来那段）",
      [m["content"] for m in s11.history("u", old_sid)] == ["老段的话", "接着老段问的"],
      _safe(s11.history("u", old_sid)))
check("★ 原段一条都没被污染",
      [m["content"] for m in s11.history("u", new_sid)] == ["新段的话"],
      _safe(s11.history("u", new_sid)))
check("★ 说过话之后它才排到最前（顺序真的跟着「说话」走）",
      [d["sid"] for d in s11.list_sessions("u")] == [old_sid, new_sid],
      _safe([d["sid"] for d in s11.list_sessions("u")]))


# ---------------------------------------------------------------- 12. dialog / pair_turns
# dialog() 是**喂模板**的（一轮轮），history() 是**喂模型**的（一条条）。
# 两个读者两种形状 —— 所以配对这件事有它自己的边界要钉。
U = lambda c: {"role": "user", "content": c}
A = lambda c: {"role": "assistant", "content": c}

check("空历史 → 空表", pair_turns([]) == [])
check("一问一答配成一条", pair_turns([U("Q"), A("A")]) == [{"q": "Q", "a": "A"}])
check("两轮配两条，顺序不乱",
      pair_turns([U("Q1"), A("A1"), U("Q2"), A("A2")])
      == [{"q": "Q1", "a": "A1"}, {"q": "Q2", "a": "A2"}])
# 下面三种"配不上"的情况都**不能丢** —— 丢了等于用户说过的话被界面当没发生。
check("★ 尾部只有问没有答（答还没落盘）：不丢，配成 a=''",
      pair_turns([U("Q1"), A("A1"), U("Q2")])
      == [{"q": "Q1", "a": "A1"}, {"q": "Q2", "a": ""}])
check("★ 连着问两句都没答：各留一条，不能只剩最后一句",
      pair_turns([U("Q1"), U("Q2")]) == [{"q": "Q1", "a": ""}, {"q": "Q2", "a": ""}])
check("★ 开头的答没有问（文件从中间坏的）：不丢，配成 q=''",
      pair_turns([A("A1"), U("Q2"), A("A2")])
      == [{"q": "", "a": "A1"}, {"q": "Q2", "a": "A2"}])

s12 = SessionStore(path=BASE / "s12.jsonl")
s12.append_turn("u", "温跃层是什么", "温跃层是…")
check("dialog() 从存储里配对（走的是真存储，不是只测纯函数）",
      s12.dialog("u") == [{"q": "温跃层是什么", "a": "温跃层是…"}],
      _safe(s12.dialog("u")))
check("对不存在的 sid 取 dialog，返回空表不崩", s12.dialog("u", "不存在") == [])
check("对不存在的 uid 取 dialog，返回空表不崩", s12.dialog("从没来过") == [])


# ---------------------------------------------------------------- 13. ★ 重启后**多段**都还在
# 第 5 节测的是"一段重启后不丢"。这一段测的是本次改造真正动的地方：
# replay 会不会像老代码那样**把老段丢掉**。丢了的话，会话列表重启后只剩一条。
p13 = BASE / "s13.jsonl"
c13 = Clock()
s13 = SessionStore(path=p13, clock=c13)
s13.append("u", "user", "第一段的问")
s13.append("u", "assistant", "第一段的答")
sid13a = s13.ensure("u")
c13.advance(3600)
sid13b = s13.new_session("u")
s13.append("u", "user", "第二段的问")
s13.append("u", "assistant", "第二段的答")

s13r = SessionStore(path=p13)                          # 新实例 = 重启
check("★ 重启后两段都在列表里（replay 不再把老段丢掉）",
      len(s13r.list_sessions("u")) == 2, _safe(s13r.list_sessions("u")))
check("★ 重启后老段的内容也读得回来（能点回去看）",
      [m["content"] for m in s13r.history("u", sid13a)] == ["第一段的问", "第一段的答"],
      _safe(s13r.history("u", sid13a)))
check("★ 重启后 current 还是原来那一段（文件里最后一行决定）",
      s13r.ensure("u") == sid13b, f"{sid13b} vs {s13r.ensure('u')}")
check("★ 重启后 select 老段照样切得动（老段是真在内存里，不是只在文件里）",
      s13r.select("u", sid13a) is True)


# ---------------------------------------------------------------- 14. current_sid（F 阶段加的）
# ★ 为什么单开一节：F 的画像抽取**每一轮**都要问一次"我现在在哪一段"
#   （profile_after_turn → sessions.current_sid）。它要是跟 ensure() 一样
#   **顺手开一段新会话**，那就成了"用户什么都没说，画像却以为开了个新会话" ——
#   而 ensure 的名字听起来就像"拿到当前那段"，很容易被误用成它。
#   所以这里把两者的差别**逐条钉死**。
c14 = Clock()
s14 = SessionStore(path=BASE / "s14.jsonl", clock=c14)
check("从没来过的 uid → 空串（不崩、不开段）", s14.current_sid("从没来过") == "",
      _safe(s14.current_sid("从没来过")))
check("★ 看一眼**不算说话**：current_sid 之后还是没这一段（ensure 才开）",
      s14.current_sid("从没来过") == "" and s14.ensure("从没来过") != "",
      _safe(s14.current_sid("从没来过")))

s14.append("u", "user", "第一句")
sid14a = s14.ensure("u")
check("有当前段 → 返回它的 sid", s14.current_sid("u") == sid14a,
      _safe((s14.current_sid("u"), sid14a)))

c14.advance(60)
sid14b = s14.new_session("u")
check("★ 开了新段之后返回的是**新**那段（跟 ensure 一致）",
      s14.current_sid("u") == sid14b != sid14a, _safe((s14.current_sid("u"), sid14b)))
check("★ select 切回老段之后，current_sid 跟着切（它读的就是 current，不是「最后开的那段」）",
      s14.select("u", sid14a) is True and s14.current_sid("u") == sid14a,
      _safe(s14.current_sid("u")))

# ★ 反面对照：current 指着一个**不在 sessions 里**的 sid 时，返回空串而不是瞎返回。
#   为什么会有这种状态：session.py 的 replay 是「最后一行过谁决定 current」（:222-226）。
#   这里直接用内部字典摆出那个状态 —— 比伪造一份坏文件稳定，量的是同一个判断。
s14._s["u"]["current"] = "一个根本没注册过的 sid"
check("★ current 指向不存在的段 → 空串（宁可说「不知道」，也不返回一个取不到内容的 sid）",
      s14.current_sid("u") == "", _safe(s14.current_sid("u")))


# ---------------------------------------------------------------- 15. take_ask（B 档：反问额度）
# ★ 为什么额度住在 SessionStore 里、而且**要落盘**：这个 store 的全部设计是
#   「内存状态 = 文件重放」。只在内存里加个计数器的话，重启就清零 —— 方向倒是安全的
#   （最多多问一次），但"一段会话最多反问一次"这条不变式在文件里就查不到证据了，
#   以后也没法从 sessions.jsonl 上量这条路到底被压了多少次。
# ★ 最要紧的一条是**换段就重置**：用户点「新对话」是"谈新的一件事"，
#   额度跟着重置才对；要是跟着进程 / 全局走，第二段会话永远反问不了。
c15 = Clock()
s15 = SessionStore(path=BASE / "s15.jsonl", clock=c15)

check("★ 还没说过话（没有会话段）→ 不给额度（这轮不可能是「接着上一轮说」）",
      s15.take_ask("u") is False, _safe(s15.take_ask("u")))

sid15 = s15.ensure("u")
check("★ 第一次要额度 → 给（一段会话的第一个反问）", s15.take_ask("u") is True,
      _safe(s15.take_ask("u")))
check("★★ 第二次 → 不给（B 档定的就是一次；这条红了就是「限量」这个功能没了）",
      s15.take_ask("u") is False, _safe(s15.take_ask("u")))
check("★ 被拒的那次**不写盘**（写一行「想反问但没额度」用处不大，降级已经记进 app.log 了）",
      len([l for l in _lines(BASE / "s15.jsonl") if l.get("event") == "ask_user"]) == 1,
      len([l for l in _lines(BASE / "s15.jsonl") if l.get("event") == "ask_user"]))

check("★ 额度用完**不影响别的功能**（它只是个小计数器，不该把会话搞坏）",
      s15.ensure("u") == sid15 and s15.append("u", "user", "接着说") is not False,
      _safe(s15.ensure("u")))

# ★★ 反问这件事**不许长进消息历史**：反问那一轮的那句话，紧接着就会由 append_turn
#    存成一条**真的 assistant 消息**。这里再存一份的话，下一轮的上下文里同一句话
#    会出现两次 —— 而且模型会以为自己"问了两遍"。
_n_before = len(s15.history("u"))
check("★★ 要额度这件事**一个消息都不加**（额度是独立的一笔账，不往 msgs 里塞东西）",
      s15.take_ask("u") is False and len(s15.history("u")) == _n_before,
      _safe((_n_before, len(s15.history("u")))))

s15.append_turn("u", "它的深度呢？", "你说的是哪一篇？")
check("★★ 一句反问在历史里只出现一次（出现两次 = 模型会以为自己问了两遍）",
      sum(1 for m in s15.history("u") if "哪一篇" in m["content"]) == 1,
      _safe([m["content"] for m in s15.history("u")]))

# 换段 → 额度重置（用户点「新对话」就是谈新的一件事）
c15.advance(60)
sid15b = s15.new_session("u")
check("★★ 换一段新会话 → 额度**重置**（跟着进程走的话，第二段会话永远反问不了）",
      sid15b != sid15 and s15.take_ask("u") is True, _safe((sid15b, s15.take_ask("u"))))
check("★ 切回**老**那段 → 用的是老段那笔账（它已经用掉了，还是不给）",
      s15.select("u", sid15) is True and s15.take_ask("u") is False,
      _safe(s15.take_ask("u")))

# ★ 重启：额度要从文件里重建（跟其他一切状态同一条规矩）
s15b = SessionStore(path=BASE / "s15.jsonl", clock=c15)
s15b.select("u", sid15)
check("★★ 重启后老段的额度还是**用掉的**（计数在文件里，不是内存里的一个裸字段）",
      s15b.take_ask("u") is False, _safe(s15b.take_ask("u")))
s15b.select("u", sid15b)
check("★ 重启后**新**段的额度也在（新段那条 new_session 行 + 一次 ask_user 行）",
      s15b.take_ask("u") is False, _safe(s15b.take_ask("u")))

# 反面对照：limit=0 就是**把这个工具关掉**（而不是"无限次"）
s15c = SessionStore(path=BASE / "s15c.jsonl", clock=c15)
s15c.ensure("v")
check("★ limit=0 → 一次都不给（关掉工具，**不是**变成无限次 —— 反着实现最危险）",
      s15c.take_ask("v", 0) is False, _safe(s15c.take_ask("v", 0)))
check("★ limit=2 → 能给两次（额度是可配的，不是写死的一）",
      s15c.take_ask("v", 2) is True and s15c.take_ask("v", 2) is True
      and s15c.take_ask("v", 2) is False, _safe(s15c.take_ask("v", 2)))

# 跨 uid 隔离（跟别的每一样：一个 uid 的额度不该借给另一个）
s15c.ensure("w")
check("★ 跨 uid 隔离：v 用光了，w 的第一次照样给",
      s15c.take_ask("w") is True, _safe(s15c.take_ask("w")))


tmp.cleanup()

print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")
sys.exit(1 if fails else 0)
