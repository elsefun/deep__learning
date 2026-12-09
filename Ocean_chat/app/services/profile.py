# -*- coding: utf-8 -*-
"""用户画像：抽（写）、读（注入）、面板分组。

跟记忆**故意不是一回事**：
  记忆 = 一堆条目、按需余弦召回（有阈值，可能一条都不给）
  画像 = 一张固定结构的表、**每轮无条件注入**（全给，但有长度天花板）
为什么分成两条通道：画像每轮都在付 prompt 预算，它错了代价更大、而且是**每轮**都在错。

抽取时机（代码里没有"会话结束"这个事件，所以用两个真实信号）：
  ① 用户离开这一段会话 → profile_on_leave
  ② 这一段从上次抽完攒够 MIN_TURNS_TO_EXTRACT 轮 → profile_after_turn（兜底）
"""
import threading

from app import runtime
from app.config import PROFILE_ENABLED
from app.services.generation import chat      # 模块级 import，尺子才能换成假货
from core import applog, profile_store

memories = runtime.memories
profiles = runtime.profiles
sessions = runtime.sessions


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

