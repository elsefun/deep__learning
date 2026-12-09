# -*- coding: utf-8 -*-
"""聊天：整页提交 + ndjson 流式两条路。"""
import time
import traceback
import json
from fastapi import Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from app.api_deps import *
from app.agent.guard import _guard_ask
from app.web import _ev, _frag, _is_on, _uid
from app.routers.pages import _page_context

router = APIRouter()


@router.post("/chat/stream")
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
    # ★ 上传文件：这一段会话挂着哪些文件，每轮**无条件**注入。
    #   这不是"让模型选要不要读"—— 文件在场是确定事实，选不选是概率。
    #   空串时 _files_block 返回空，整段不出现（跟 memories/profile 同款约定）。
    files_text = upload_store.render(uid, sessions.current_sid(uid))
    # 给路由器看的一行摘要：必须带 file_id，否则它调 read_upload 时只能瞎编。
    files_hint = upload_store.brief(uid, sessions.current_sid(uid))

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
                                 stream=True, files=files_text, files_hint=files_hint,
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

            # 4.0 ★ 图表：模型调了 chart_metric 且没报错 → 发一张"待取数"的图卡。
            #     不把 option 塞进事件：那是几十 KB；更重要的是 ECharts 必须在元素
            #     进 DOM 之后 init。前端拿到 metric 再请求 /charts/one。
            if (decision and decision.get("tool") == TOOL_CHART
                    and tool_result and not tool_result.startswith("工具没执行成功")):
                _m = (decision.get("args") or {}).get("metric")
                yield _ev({"type": "chart",
                           "html": _frag("_frag_chart.html", metric=_m)})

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


@router.post("/chat",response_class=HTMLResponse)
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
    # ★ 上传文件：这一段会话挂着哪些文件，每轮**无条件**注入。
    #   这不是"让模型选要不要读"—— 文件在场是确定事实，选不选是概率。
    #   空串时 _files_block 返回空，整段不出现（跟 memories/profile 同款约定）。
    files_text = upload_store.render(uid, sessions.current_sid(uid))
    # 给路由器看的一行摘要：必须带 file_id，否则它调 read_upload 时只能瞎编。
    files_hint = upload_store.brief(uid, sessions.current_sid(uid))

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
                             stream=False, files=files_text, files_hint=files_hint,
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

    # ★ 图表（跟 /chat/stream 同一套语义）：模型调了 chart_metric 且没报错，
    #   就在页面里插一张图。骨架由模板 include 出来，前端脚本按 data-chart-metric 取数。
    chart_metric = ""
    if (decision and decision.get("tool") == TOOL_CHART
            and tool_result and not tool_result.startswith("工具没执行成功")):
        chart_metric = str((decision.get("args") or {}).get("metric") or "")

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
            chart_metric=chart_metric,
        )
        # ★ E1-b：这里原来有个 "history_json" 的键。它是个**死键** ——
        #   模板里从来没引用过（模板读的是 question / answer 那几个）。
        #   顺手删掉：一个没人读的键留在那儿，下一个人会以为它在起作用。
    )

