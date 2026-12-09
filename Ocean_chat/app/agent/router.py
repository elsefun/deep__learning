# -*- coding: utf-8 -*-
"""路由：工具说明书 → 提示词；一次独立模型调用 → 一条决策记录。

★ 这是"手搓 function calling"的那一半：模型只输出一行 JSON，
  校验、兜底、留痕全在这里做（原生 tools 由 API 保证 schema，这里得自己兜）。
★ 兜底必须标 by_fallback —— 不允许"关键词规则替模型选了"伪装成模型决策。
"""
import json
import re

from app.agent.history import _router_history_block
from app.agent.tools.registry import TOOLS
from app.config import *   # TOOL_* / HINTS / ROUTER_MAX_TOKENS
from app.services.generation import chat_verbose

from app.config import ENGINE

if ENGINE == "online":
    from engines.Ocean_RAG_online import parse_model_json_output
else:
    from engines.Ocean_RAG import parse_model_json_output


def build_router_prompt(files_hint: str = ""):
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
        # ★ 出图的例子：不给的话，模型听到"画个图"会去检索（然后拿一堆文字回来）。
        '  用户：把海温趋势画成图看看 → {"tool": "chart_metric", "args": {"metric": "temperature"}}',
        # ★ 大数据三段式：提交 -> 查进度 -> 查结果。例子必须带上 file_id / dataset_id，
        #   否则模型会自己编一个 id（它手里只有文件卡上那串是真的）。
        '  用户：把这个文件跑一遍 ODS 到 ADS → '
        '{"tool": "bigdata_process", "args": {"file_id": "文件卡上的 file_id"}}',
        '  用户：刚才那个任务跑完了吗？ → '
        '{"tool": "bigdata_status", "args": {"file_id": "文件卡上的 file_id"}}',
        '  用户：这个数据集的分析结果怎么样？ → '
        '{"tool": "bigdata_result", "args": {"dataset_id": "upload_文件id"}}',
        '  用户：刚才那个任务失败了，重试一下 → '
        '{"tool": "bigdata_process", "args": {"file_id": "文件卡上的 file_id", "retry": true}}',
    ]
    if files_hint:
        # ★ 有上传文件时才出现。这里**必须把 file_id 也交给路由器** ——
        #   只告诉它"有文件"是不够的：它要调 read_upload 时得知道 id，
        #   否则会自己编一个占位符（实测就是"请提供文件卡上的 file_id"）。
        #   同时挡住 ocean_metric：那是数据库指标，跟用户的文件毫无关系。
        lines += [
            "",
            "★ 用户这次上传了文件（下面是真实 id，翻页时**照抄**，不要编）：",
            "  " + str(files_hint).replace("\n", "\n  "),
            "  问文件内容 → 选 search_knowledge / direct_answer 都可以（文件内容会出现在回答上下文里）；",
            "  要看预览 5 行之外的具体行 → 选 read_upload，file_id 用上面那串；",
            "  要入仓 / 跑 ODS→DWD→DWS→ADS → 选 bigdata_process，file_id 用上面那串；",
            "  问任务进度 → 选 bigdata_status；问已注册数据集的结果 → 选 bigdata_result；",
            "  ★ 绝不能选 ocean_metric（那是海洋数据库里的固定指标，不是用户上传的文件）。",
        ]
    return "\n".join(lines)


def _fallback_route(user_query, files_hint=""):
    """关键词兜底：模型 JSON 失败时，至少把大数据任务接住。

    这条路的输入只有用户原话和文件卡摘要，所以能拿到的 id 必须从里面**抄**，
    不允许编一个：file_id 从 `file_id=...` 取，dataset_id 从 `upload_...` 取，
    job_id 从 `bg_...` 取。拿不到就不选工具，退回 direct_answer。
    """
    q = str(user_query or "").strip()
    low = q.lower()
    hint = str(files_hint or "")
    fid_m = re.search(r"file_id\s*[=:：]\s*([0-9A-Za-z_]{1,24})", hint)
    fid = fid_m.group(1) if fid_m else ""
    jid_m = re.search(r"bg_[0-9a-fA-F]{12}", q)
    ds_m = re.search(r"upload_[a-z0-9_]{1,24}", low)
    jid = jid_m.group(0) if jid_m else ""
    ds = ds_m.group(0) if ds_m else ""

    wants_result = any(k in q for k in ("结果", "摘要", "列质量", "Top 值", "top 值", "分析结果"))
    wants_status = any(k in q for k in ("进度", "跑完", "好了吗", "状态", "到哪", "完成了没"))
    wants_process = any(k in q for k in ("处理", "跑一遍", "入仓", "四层", "提交", "注册"))
    wants_retry = any(k in q for k in ("重试", "重新跑", "再跑一次", "再试一次", "重新处理"))
    bigdata = (any(k in low for k in BIGDATA_HINTS) or bool(jid or ds)
               or (bool(fid) and (wants_process or wants_retry)))

    if bigdata:
        if wants_result and ds:
            return TOOL_BIGDATA_RESULT, {"dataset_id": ds}
        if wants_result and fid:
            return TOOL_BIGDATA_RESULT, {"dataset_id": "upload_" + fid.lower()}
        if jid:
            return TOOL_BIGDATA_STATUS, {"job_id": jid}
        if ds:
            return TOOL_BIGDATA_STATUS, {"dataset_id": ds}
        if fid:
            if wants_retry:
                return TOOL_BIGDATA_PROCESS, {"file_id": fid, "retry": True}
            if wants_process or not wants_status:
                return TOOL_BIGDATA_PROCESS, {"file_id": fid}
            return TOOL_BIGDATA_STATUS, {"file_id": fid}
        return TOOL_DIRECT, {}

    if any(h in q for h in OCEAN_HINTS):
        return TOOL_SEARCH, {"query": q}
    return TOOL_DIRECT, {}


def route_tool(user_query: str, history_msgs=None, analysis: str = "",
               observations: str = "", files_hint: str = ""):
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
    msgs = [{"role": "system", "content": build_router_prompt(files_hint)}]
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
    #   大数据任务必须有这条兜底：模型一旦 JSON 失败，以前会落到 direct_answer，
    #   用户看到的是"我可以帮你处理"而不是真的提交任务。_fallback_route 只从
    #   用户原话 / 文件卡摘要里抄 id，不编 id、不写 SQL。
    name, args = _fallback_route(user_query, files_hint)
    # 模型原始输出已经由上面那条 [工具路由] 日志打全了，这里只标记"没解析成功"。
    # 注意：这行别放 emoji —— 中文 Windows 的 PowerShell 控制台是 GBK，
    # 打 emoji 会抛 UnicodeEncodeError，兜底日志自己把请求搞挂，比不兜底还糟。
    print(f"[route_tool] 路由失败 → 按关键词兜底为 {name}（原始输出见上面那条日志）")
    if name == TOOL_SEARCH:
        args = {"query": user_query}
    return _decision(name, args, raw, by_fallback=True)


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

