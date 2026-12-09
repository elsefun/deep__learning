# -*- coding: utf-8 -*-
"""循环里的守卫：ask_user 的额度（一段会话最多反问一次）。

★ 做成回调而不是写进循环本体：循环因此保持"不认 uid、不碰 store"，能单独测。
★ 判 + 扣必须在 store 的锁里**原子**完成，否则连点两下会都反问（TOCTOU）。
"""
from app import runtime
from app.config import ASK_USER_PER_SESSION, TOOL_ASK
from core import applog

sessions = runtime.sessions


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

