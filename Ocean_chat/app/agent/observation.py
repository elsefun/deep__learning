# -*- coding: utf-8 -*-
"""循环里的观察结果：压成摘要回灌路由器 / 合并成最终上下文 / 渲染动作块。

★ 两条口径别搞混：
  · 路由看**摘要**（≤1200 字，标题 + 前 200 字）—— 它只需要判断"够不够"
  · 生成看**全文**（≤预算）—— 它要负责作答
"""
from app.config import OBS_ITEM_CHARS, OBS_MAX_CHARS
from core.context_builder import render_context, trim_by_blocks


def _router_observation_block(obs, max_chars=OBS_MAX_CHARS, item_chars=OBS_ITEM_CHARS):
    """★ G1：把循环里已经取到的资料压成**一段摘要**，回灌给路由器问"够不够"。

    形状逐条抄 `_router_history_block`（理由见那个函数的长注释）：压成 **user 侧文本**、
    每条截断、末尾钉一句"别接着写上面那段" —— 自回归惯性才是病根，
    光把它挪到 user 侧只是削弱，不是切断。

    ★ 为什么这里【只放摘要、绝不放全文】：这一段的全部意义就是**别把 12k 塞进路由器**。
      正文（`o["text"]`，可能就是满预算的一整篇）是留给**最后那次生成**的；
      路由器要的是"我上一步查到了什么主题"，那是标题和前 200 字就够了的事。
      把全文喂进来 = 循环多花的这次路由调用直接变成一次更贵的调用，白做。

    ★ 末尾那段"下一步怎么办"是**这个循环唯一的终止信号出口** —— 用的是已有的
      `direct_answer`，不是新加一个 `finish` 动作（那会扰动 build_router_prompt
      和现有 18/18 路由断言）。语义靠这段话现场说清楚，工具表一个字都不用改。

    :param obs: [{"step", "tool", "args_json", "chunks", "text", ...}, ...]，按时间序
    :return: 字符串；obs 为空时返回 ""（★ 调用方据此决定**完全不插**这一段）
    """
    if not obs:
        return ""
    head = "【你在这次提问里已经做过的查询】"
    # ★ 尾段必须无条件留下（它是终止信号的说明书），所以先把它和头段的长度算进去，
    #   剩下的空间才给条目 —— 否则"资料一多就把出口说明挤没了"，
    #   模型看不见 direct_answer 那条路，只能一直查下去。
    tail = ("\n【以上只是摘要 —— 正文会在你决定开始回答之后一次性给你。】\n\n"
            "【现在决定下一步】\n"
            "- 还差关键的一环 → 再输出一行工具调用 JSON"
            "（换个关键词再查一次，或者用 read_document 点名叫某一篇）；\n"
            "- 需要把查到的数算出来 / 换算单位 → 输出 calculate 或 convert_units 那一行 JSON"
            "（算完还能继续查）；\n"
            "- 已经够回答了 → 输出 {\"tool\": \"direct_answer\", \"args\": {}}，"
            "表示停止查资料、开始作答。\n"
            "【只输出一行 JSON，别接着写上面的内容。】")
    # ★ G2：动作步（calculate / convert_units）**先渲染、单独渲染**。
    #   · 先渲染：它们是模型下一步推理的输入，被资料条目挤出 1200 字预算 = 等于没做过，
    #     模型会再算一遍（多花一步）。
    #   · 单独渲染：动作没有"资料"，照旧格式会写成「拿到 0 份资料」——
    #     模型看见 0 会以为算失败了。
    body, used = [], len(head) + len(tail)
    ordered = ([o for o in obs if o.get("kind") == "action"] +
               [o for o in obs if o.get("kind") != "action"])
    for o in ordered:
        if o.get("kind") == "action":
            # 剥掉那句给**生成**用的注解（"照抄不许重算"）—— 路由器要的是"算出来是什么"。
            # 换行同样压平：错误信息里带换行就能在提示词里伪造一个新段落（同资料那条）。
            flat = " ".join(str(o.get("text", "")).split())
            if flat.startswith("【工具"):
                flat = flat.split("】", 1)[-1].strip()
            cap = 400 if str(o.get("tool", "")).startswith("bigdata_") else item_chars
            lines = [f"- 第{o.get('step')}步 你调用了 {o.get('tool')}"
                     f"({o.get('args_json') or '{}'})，程序算出的结果是：{flat[:cap]}"]
        else:
            lines = [f"- 第{o.get('step')}步 你调用了 {o.get('tool')}"
                     f"({o.get('args_json') or '{}'})，拿到 {len(o.get('chunks') or [])} 份资料："]
            for g in (o.get("chunks") or []):
                # 压成一行：摘要里混进换行，就能在提示词里伪造出一个新段落（同 memory_context 那个口子）
                flat = " ".join(str(g.get("text", "")).split())
                lines.append(f"  · {g.get('title', '')}：{flat[:item_chars]}")
        block = "\n".join(lines)
        if used + len(block) > max_chars:
            if not body:                      # 一条都还没列 → 至少把第一次查询截短塞进去，
                room = max_chars - used       # 让模型知道"我查过"（否则它会把同一件事再查一遍）
                if room > 40:
                    body.append(block[:room] + "…")
            break                             # 装不下的整条不列 —— 头尾照留
        body.append(block)
        used += len(block)
    return head + "\n" + "\n".join(body) + tail


def _merge_observations(obs, budget):
    """★ G1：把循环里 N 步取到的资料拼成**一段**参考资料。纯函数，返回 (context, groups)。

    · **同 title 去重**：两步都捞到同一篇 → 只留一份。语料里 title 存的就是原问题文本
      （context_builder 那句注释），同 title 就是同一份资料，重复摆两份只是白占预算。
    · ★ **新的在前** —— 第 2 步是模型看过第 1 步之后才决定要的，更贴近它当时缺的那一块；
      预算不够时先保它。
      ⚠️ 这是一个**没实测过的旋钮**：没有数据说它比"旧的优先"好。先定死是为了让行为可复现，
      等 G3 的 eval_agent.py 出数再调 —— 别在尺子出数之前把它当"已经验证过的选择"。
    · 裁剪直接复用 `context_builder.trim_by_blocks`（**按整块裁**，不是按字符截）——
      那是 C1-d 实测买来的：字符截会让 25 题里 9 题交半截，半句话被当成一份完整资料喂下去。
      渲染用 `render_context`，于是编号从 1 连续排下来，两步之间不会冒出两个"资料1"。

    为什么不把两步的原始 hits 合起来重走一遍 `build_context`：那要改 `rag_pipeline` 的
    返回值（它现在吐的是**已经拼好的组**，没有 id/source，喂不回 merge_siblings），
    而那个 3 元组是 C3 钉过的契约（eval_generation.retrieve 也照它写）。这里只用两个
    现成纯函数，检索层一个字节都不动。
    """
    groups, seen = [], set()
    for o in reversed(obs):                       # 新的一步先占位
        for g in (o.get("chunks") or []):
            t = g.get("title", "")
            if t in seen:
                continue
            seen.add(t)
            groups.append(g)
    kept, _ = trim_by_blocks(groups, budget)
    return render_context(kept), kept


def _render_action_block(acts, max_chars=500):
    """★ G2：把循环里**执行过的动作**（calculate / convert_units）拼成一段，放在资料**前面**。

    ★ 为什么必须放前面：模型读上下文是从头读的。算好的数落在 12k 资料之后，
      跟没给差不多（MH04 那条实测：一次塞 12 块，第 9~12 块基本被无视）。

    ★ 为什么用 `a["text"]` 而不是 `a["result"]`：text 里带着
      「这是程序算出来的准确结果：照抄，不许自己重算」那句注解 —— 少了它，
      模型会热心地"帮忙验算"一遍，然后拿自己算错的数把工具给的（对的）覆盖掉。
      （同 `run_tool` 里 PURE_TOOLS 分支那句话的理由，见那里的长注释。）
    """
    if not acts:
        return ""
    lines = ["【本轮你已经调用程序算出来的结果 —— 直接照抄，不许自己重算】"]
    for a in acts:
        text = str(a.get("text", ""))
        # 大数据工具给的是结构化结果，500 字连摘要都放不下；单条放宽到 1800。
        # 动作步最多 2 步，总量仍受 RAG_CONTEXT_BUDGET 约束。
        cap = 1800 if str(a.get("tool", "")).startswith("bigdata_") else max_chars
        lines.append(text[:cap])
    return "\n".join(lines)

