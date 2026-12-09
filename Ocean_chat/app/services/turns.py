# -*- coding: utf-8 -*-
"""轮次副作用：问答落盘 + 历史裁剪。

这两个是"每一轮都要跑、但跟业务判断无关"的活儿，所以单独一层。
"""
import json

from app.config import HISTORY_KEEP_TURNS, HISTORY_MAX_CHARS, LOG_DIR


def log_turn(record: dict):
    """把一轮问答追加到 logs/turns.jsonl。任何失败都只打印，不往外抛。

    ★ 日志是副产品，不该把主流程拖下水 —— 所以整段套 try。
    """
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[log_turn] 落盘失败（不影响本次问答）：{e!r}")


def _history_chars(msgs) -> int:
    """历史一共占多少字符。中文大约 1 字符 ≈ 1 token，所以拿字符数当 token 预算用。"""
    return sum(len(str(m.get("content", ""))) for m in msgs)


def trim_history(history_msgs):
    """把历史裁到预算内：从最老的【整轮】开始丢，最近 HISTORY_KEEP_TURNS 轮保底不动。

    必须成对丢（user+assistant 一起），否则会剩一个孤立的 assistant 消息开头，
    模型会以为轮到自己接话，答非所问。

    下一步的升级点：丢掉的轮次别硬扔，压成一句摘要（那才叫真正的"记忆压缩"）。
    现在先硬丢——等日志告诉你真实对话到底多长，再决定值不值得做。
    """
    msgs = [m for m in history_msgs if isinstance(m, dict)]   # 防御：前端传来的可能不干净
    keep = HISTORY_KEEP_TURNS * 2
    while len(msgs) > keep and _history_chars(msgs) > HISTORY_MAX_CHARS:
        del msgs[0:2]        # 成对丢掉最老的一轮
    return msgs
