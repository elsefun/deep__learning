# -*- coding: utf-8 -*-
"""生成侧：调模型、打日志、深度思考、收尾。

★ 引擎的 import 放在这里而不是 app/bootstrap：ENGINE 决定"用哪套 prompt / chat"，
  而且 englis 模块在 import 时就要设好 HF 离线变量。main 已经先 import 过引擎，
  所以这里拿到的是**同一个已加载的模块**，不会重复加载模型。
"""
import time

from app.agent.history import _recent_turns
from app.config import ENGINE, THINK_MAX_CHARS, THINK_MAX_TOKENS

if ENGINE == "online":
    from engines.Ocean_RAG_online import chat, chat_stream
else:
    from engines.Ocean_RAG import chat, chat_stream


def _console_safe(text: str) -> str:
    """把字符串压成 GBK 能打出来的样子（emoji 变 ?，中文原样保留）。"""
    try:
        return text.encode("gbk", errors="replace").decode("gbk")
    except Exception:
        return "[输出含控制台无法显示的字符]"


def chat_verbose(messages, tag, **kwargs):
    """调 chat()，把参数原样穿透，打完日志后返回原始文本。

    为什么包一层而不去改引擎里的 chat()：引擎是命令行那条路也在用的，
    "日志贴在哪、打不打、打多细"是**网页端**自己的事，不该塞进共用件。
    """
    t0 = time.perf_counter()
    raw = chat(messages, **kwargs)
    print(f"\n===== [{tag}] {time.perf_counter() - t0:.1f}s =====")
    print(_console_safe(raw))
    return raw


def chat_verbose_stream(messages, tag, **kwargs):
    """chat_stream() 的日志版：边流边透传，流完了打一条同样格式的日志。

    为什么要先攒齐再打：分片是网络切的，一段可能只有半个词；更要命的是 GBK 控制台，
    一个 emoji 被切成两半时每一半都不是合法字符，逐段打印会抛 UnicodeEncodeError
    —— 【正在流的那次请求会被自己的日志搞挂】。
    """
    t0 = time.perf_counter()
    buf = []
    for delta in chat_stream(messages, **kwargs):
        buf.append(delta)
        yield delta
    print(f"\n===== [{tag}] {time.perf_counter() - t0:.1f}s =====")
    print(_console_safe("".join(buf)))


def build_think_prompt():
    """深度思考（第一次调用）的系统提示词。

    故意【不】要求 JSON：分析本来就是自由文本，硬套 JSON 只会多一个解析失败点。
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
        # ★ 这个数字直接引用 THINK_MAX_CHARS：写死两处早晚会漂。
        f"篇幅 {THINK_MAX_CHARS} 字以内，直接开始写，不要写「好的」「分析如下」这种开场白。",
    ]
    return "\n".join(lines)


def think_question(user_query: str, history_msgs=None) -> str:
    """深度思考（第一次调用）：让模型先分析问题，返回那段分析文本。

    这里不解析、不校验格式 —— 模型写歪了也照样能当上下文用，
    最坏情况是"这次分析没用"，而不是"这次请求失败"。
    """
    msgs = [{"role": "system", "content": build_think_prompt()}]
    msgs += _recent_turns(history_msgs)
    msgs.append({"role": "user", "content": user_query})
    # 分析不需要"稳定复现"，给点温度让它想得开（0.3：比路由活、比聊天稳）
    return chat_verbose(msgs, "深度思考",
                        temperature=0.3, max_tokens=THINK_MAX_TOKENS).strip()


def think_question_stream(user_query, history_msgs=None):
    """深度思考的流式版：同一套提示词和参数，只是边生成边吐。"""
    msgs = [{"role": "system", "content": build_think_prompt()}]
    msgs += _recent_turns(history_msgs)
    msgs.append({"role": "user", "content": user_query})
    # 标签带"(流式)"，控制台里能一眼分出这次是流式还是整页提交
    yield from chat_verbose_stream(msgs, "深度思考(流式)",
                                   temperature=0.3, max_tokens=THINK_MAX_TOKENS)


def _parse_answer(raw_output):
    """回答的收尾：把模型吐出来的东西变成"给用户看的正文"。

    ★ 拆掉 JSON 信封之后这里**只剩 strip**，但函数留着 ——
      它是一道将来会重新长回来的缝（去围栏、去"回答："前缀…只改这一处）。
    """
    return (raw_output or "").strip()


def _generate(msgs, tag, stream):
    """跑一次"生成回答"，逐条产出 ("delta", 增量) ，最后一条是 ("done", 全文)。

    stream=False 时**一条 delta 都不吐**，直接给 done：本地引擎的 chat_stream 是
    故意留的 NotImplementedError，老路必须走 chat()。
    """
    if not stream:
        yield ("done", chat_verbose(msgs, tag))
        return
    buf = []
    for d in chat_verbose_stream(msgs, tag):
        buf.append(d)
        yield ("delta", d)
    yield ("done", "".join(buf))
