# -*- coding: utf-8 -*-
"""ReAct 循环本体：路由 →（取数/动作 → 再路由）* → 生成一次。

★ 六条终止条件 + 十个 exit 值。**没有 exit 就分不清"模型说够了"和"步数被掐断"**，
  也就没法回答"MAX_STEPS 该不该调"。

★ 只生成一次：实测多跳多捞回的资料没转化成答案（覆盖度 39.1% → 39.9%），
  循环的价值是**聚焦**，不是把两批资料各生成一遍再缝起来。
"""
import time

from app.agent.observation import (_merge_observations, _render_action_block,
                                   _router_observation_block)
from app.agent.router import route_tool
from app.agent.tools.runner import run_tool
from app.config import *
from app.config import ENGINE
from app.services.generation import _generate, _parse_answer
from core import applog
from ingest.OREantest import read_document

if ENGINE == "online":
    from engines.Ocean_RAG_online import RAG_CONTEXT_BUDGET, chat_prompt, rag_prompt
else:
    from engines.Ocean_RAG import RAG_CONTEXT_BUDGET, chat_prompt, rag_prompt


def agent_loop(user_query, history_msgs, analysis="", memories="", profile="",
               stream=False, guard=None, steps=None, files="", files_hint=""):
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
                           stream=stream, memories=memories, profile=profile, files=files):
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
                              observations=_router_observation_block(opts),
                              files_hint=files_hint)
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
                               gather_only=True, files=files):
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
        msgs = rag_prompt(user_query, context, history_msgs, analysis, memories, profile, files)
    else:
        # 走到这儿只有一种可能：有一步取数失败了/空手而归，且之前也没取到东西。
        # 那就当闲聊答（跟 G1 之前 direct_answer 那条路同一个形状）——
        # 别硬塞一段空参考资料进 rag_prompt，那会让模型对着"资料："后面的一片空白编。
        chunks = []
        msgs = chat_prompt(user_query, history_msgs, memories, profile, files)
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

