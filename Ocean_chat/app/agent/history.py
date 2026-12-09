# -*- coding: utf-8 -*-
"""给模型看的"短历史"。

两种形状，用途不同：
  _recent_turns         → 消息列表（给深度思考 / 生成用）
  _router_history_block → 压平的一段 user 文本（给**路由**用）

★ 路由为什么不能吃真 assistant 消息：模型会接着往下写那条消息，而不是吐 JSON。
  实测复现见 _router_history_block 的注释（2026-10-16）。
"""
from app.config import ROUTER_HISTORY_CHARS, ROUTER_HISTORY_TURNS


def _recent_turns(history_msgs, turns=ROUTER_HISTORY_TURNS,
                  max_chars=ROUTER_HISTORY_CHARS):
    """把历史压成"给模型看的短历史"：最近几轮、每条只截开头一小段。"""
    out = []
    for m in (history_msgs or [])[-turns * 2:]:
        out.append({"role": m.get("role", "user"),
                    "content": str(m.get("content", ""))[:max_chars]})
    return out


def _router_history_block(history_msgs, turns=ROUTER_HISTORY_TURNS,
                          max_chars=ROUTER_HISTORY_CHARS):
    """★ 给路由用的历史：压成**一段文本**放在 user 侧，**不还原成 assistant 消息**。

    跟 `_recent_turns` 只差这一点（一个是消息列表、一个是字符串），
    但这一点是实测买来的 —— 2026-10-16 `_probe_route.py` + 真机复现：

      把历史还原成真的 assistant 消息时，模型**会接着往下写那条消息**，而不是吐 JSON。
      触发场景正好砸在 `list_topics` 上（它的回答本身就是一张 30 行清单）：
        同一段会话里再问一次"你都能查什么" → 路由器把上一轮的清单**续写**下去。
        ① 不是 JSON → 解析失败 → 关键词兜底 → direct_answer（连目录都没拿到）
        ② 截断点**之后全是编的**：它照着前 6 项真名续造了第 7~30 项

    ★ 为什么本文件早就该这么写：`router.route_tool` 里那段注释（分析为什么不装成
      assistant）说的**就是同一个机制**。当时只把【分析】挪出来，【历史】还留在
      assistant 侧，于是同一个坑换个入口又踩了一次。

    ★ 附带好处：路由要的是"上一轮聊的是什么"，这个信息**在用户那句问题里**就够了。
    """
    lines = []
    for m in (history_msgs or [])[-turns * 2:]:
        role = m.get("role", "user")
        who = "用户" if role == "user" else "助手"
        lines.append(f"{who}：{str(m.get('content', ''))[:max_chars]}")
    if not lines:
        return ""
    # ★ 最后必须钉一句"别接着写上面那段"：自回归惯性才是病根，
    #   光把它挪到 user 侧只是削弱，不是切断。
    return ("【之前的对话（仅供参考，用来理解指代）】\n" + "\n".join(lines) +
            "\n【以上是历史。现在只需要给**当前问题**挑一个工具，输出一行 JSON。】")
