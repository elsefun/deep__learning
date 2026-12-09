# -*- coding: utf-8 -*-
"""工具执行：把一个"工具 + 参数"变成事件流（sources / delta / done / observation）。

★ 一份实现两条用法：
  · gather_only=False → 执行完**接着生成**（单跳、整页提交那条路）
  · gather_only=True  → 取数做完就短路，只吐 observation（循环用）
  所以"取数逻辑"永远只有一份，不会出现两份实现漂移。

★ client 是启动期资源：main_web 在初始化 Milvus 后绑定进来（裸名字让尺子能塞假货）。
"""
import json

from app.agent.router import _clamp_top_k
from app.agent.tools.registry import PURE_TOOLS, TOOLS
from app.config import *
from app.config import ENGINE
from app.services.generation import _generate, _parse_answer
from app.services.retrieval import rag_pipeline
from core import applog
from core.context_builder import render_document_tool
from core.kb_topics import list_topics, render_topics_tool
from ingest.OREantest import COLLECTION_NAME, read_document

if ENGINE == "online":
    from engines.Ocean_RAG_online import chat_prompt, rag_prompt
else:
    from engines.Ocean_RAG import chat_prompt, rag_prompt

client = None
collection_name = COLLECTION_NAME


def run_tool(tool_name, args, user_query, history_msgs, analysis="", stream=False,
             memories="", profile="", gather_only=False, files=""):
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
        msgs = rag_prompt(user_query, context_text, history_msgs, analysis, memories, profile, files)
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
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile, files)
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
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile, files)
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
        msgs = chat_prompt(user_query, history_msgs, memories, profile, files)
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
        if tool_name in (TOOL_BIGDATA_PROCESS, TOOL_BIGDATA_STATUS, TOOL_BIGDATA_RESULT):
            # 这三个工具返回的是**真实任务状态**，不是模型可以自由发挥的素材。
            # 尤其是 job_id / dataset_id / 行数 / 失败原因，必须原样保留。
            tool_ctx = (f"【工具 {tool_name} 返回的真实任务状态】\n{result_text}\n"
                        "【写回答的要求】只根据上面的 job_id、dataset_id、状态和数字回答；"
                        "不许编造进度、行数或结果。任务没跑完就明确说没跑完，并告诉用户稍后再查。"
                        "不要重复提交同一个文件。")
        elif tool_name == TOOL_CHART:
            # 图已经画出来了（前端会渲染），回答该做的是"读图"，不是把表再抄一遍。
            # 数字仍然不许改 —— 只是不再要求逐行复述（实测那样会吐一整屏数字）。
            tool_ctx = (f"【工具 {tool_name} 已经画出一张图，用户能在回答下方看到】\n"
                        f"{result_text}\n"
                        "【写回答的要求】只写 2~3 句结论（趋势方向、极值、异常点）。"
                        "禁止逐行复述表格，禁止说『图表已生成』——那是界面的事。"
                        "引用的数字必须与上面完全一致。")
        else:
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
        msgs = rag_prompt(user_query, tool_ctx, history_msgs, analysis, memories, profile, files)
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

