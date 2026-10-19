# -*- coding: utf-8 -*-
"""
context_builder.py —— C1：把检索回来的命中组装成"喂给模型的资料"。

【它解决什么问题】
检索回来的候选里，常常有近一半是**同一道题的另一段**（C1 探查实测：25/25 题都有，
多余块占 47% 的坑）。直接丢给模型 = 8 个坑位里近一半塞的是碎片，
而且同一道题的后几段全丢了 —— 模型只看到开头，自然答不全。

【它做三件事】
  ① 拼接：同一道题 + 原文相邻的块 → 合成一份完整资料
  ② 裁剪：按【整块】裁，绝不切碎。切碎 = 把半句话当成一份完整资料喂给模型
  ③ 溯源：标 `title`（原问题），不标 `source`
     —— source 是数据文件路径，C1 探查实测 200 条命中只有 1 种值，对用户零信息量

【拼接规则只有一条】同 title  AND  id 差 1  →  拼
    · 同 title 但 id 差 > 1 → **不拼**：我们手上缺了中间那一块，
      焊上去等于拼出一段**不存在的连续性**。
    · 同一道题**可以有多个不连续的段** → 所以绝不能改成"同 title 全拼"。
    · 不同 title → 不拼。

★★ 2026-10-15 更正一个说法（_chk_gap.py 实测过）。原先这里写着
    "缺号只可能是中间那块被入库去重删了"。**这句话是错的。**
    拿自检里那个"缺 92624"的样本去查：92624 在库里好好的，
    跟兄弟块 title 一字不差，按 title 捞全篇能捞到连号的 5 块（92622..92626）。
    真相是：**检索路只看得到候选池（top-30）里的一部分**，
    缺号 = "那一块没被检索回来"，**不是库里没有它**。

    规则本身没变、也对 —— 手上没有的东西就是不能焊。变的只是**理由**，
    而理由很重要：照着旧说法会以为"库里真缺这一段"，于是认了；
    照着新说法就会想到"**那块就在库里，去把它捞回来就行**" ——
    这正是 read_document（精读）在干的事：它按 title 查全部 chunk，
    所以它那一路**根本不会出现缺号**（120 篇随机抽样 + 上面那个样本，实测 n_runs 全是 1）。

【为什么是 title 而不是 source】
    title 存的**就是原问题文本**（切块时 metadata 整体复制给每个 chunk），
    所以"同一个 title" = "同一道题" = "同一篇回答被切开的几段"。

【纯函数】
    不读文件、不连库、不加载模型 —— 所以 eval_context.py 的尺子能直接 import 它，
    **尺子量的就是生产代码本身**，不会出现"尺子绿了但线上没走这段"的假象。

自检（不加载任何模型，约 1 秒）：
    ../venv/Scripts/python.exe context_builder.py
"""
import json           # noqa: F401  （保留给调用方做序列化时的习惯导入，无副作用）

TOP_N = 8             # 默认取几份资料（≈ 线上的 top-8 语义，只是"份"取代了"条"）
MERGE_RECALL = 30     # 要拼出 TOP_N 份，得喂多少条候选。
#                       C1-a 实测：只有 30 条能让 25/25 题都拼出 8 份
#                       （N=20 差 2 题、N=16 差 5 题、N=8 差 25 题）。
#                       ⚠️ 这个数不花额外时间：精排对整个池子一次算完，top_k 只是最后切一刀。
TITLE_LIMIT = 80      # 溯源里塞的标题最多几个字（原问题可能很长，压平+截断防喧宾夺主）


def _flat_title(t, limit=TITLE_LIMIT) -> str:     # t = 标题（title，存的【就是原问题文本】）
    """把标题压成一行的短标签：换行/多空格全压平，超长截断。

    为什么要压平：标题会被塞进 context 的方括号里，里面一旦带换行，
    模型就会把它读成正文的一部分 —— 溯源标记反而污染了资料。
    """
    t = " ".join(str(t or "").split())          # 顺带把 None / 非字符串都收住
    if not t:
        return "（未标注）"
    return t if len(t) <= limit else t[:limit] + "…"


def render_piece(g, k) -> str:                    # g = 一份资料；k = 第几份（从 1 起，渲染成"资料1"）
    """一份资料渲染出来的那一段（裁剪和最终渲染共用它，保证两处口径一致）。"""
    return f"\n【资料{k}｜出自问题：{_flat_title(g['title'])}】\n{g['text']}"


def render_context(groups) -> str:
    """把资料列表拼成喂给模型的 context 字符串。"""
    # enumerate(..., start=1)：k 从 1 开始编号 —— 渲染出来是"资料1"，不是"资料0"
    return "".join(render_piece(g, k) for k, g in enumerate(groups, start=1))


def _id_runs(sorted_items, id_of):
    """把**已按 id 升序排好**的条目切成若干"id 连续段"：只有差 1 才算原文里挨着。

    ★ 全项目只有这一份实现 —— merge_siblings（检索路）和 assemble_document（精读路）
      都调它。写成两份迟早漂移，而那正是 C1 花学费买来的教训（"两份实现必然漂移"）。

    切法（含"最后一段别忘了 push"这个经典 off-by-one）：
        [1,2,3, 9,10]  →  [[1,2,3], [9,10]]
    缺号 4..8 的意思见文件头（★ 那里更正过一个说错的理由）：
    **我们手上缺了中间那一块** —— 检索路上是"没被检索回来"，
    精读路上是"库里真没有"（实测几乎不发生）。两种情况都只能断开，
    因为焊上去等于拼出一段不存在的连续性。
    """
    if not sorted_items:
        return []
    runs, cur = [], [sorted_items[0]]
    for prev, nxt in zip(sorted_items, sorted_items[1:]):
        if id_of(nxt) - id_of(prev) == 1:     # id 差 1 → 在原文里挨着
            cur.append(nxt)
        else:
            runs.append(cur)                  # 中间缺号 → 断在这里，另起一段
            cur = [nxt]
    runs.append(cur)                          # ★ 别忘了最后一段（循环里只 push 了"断点前的"）
    return runs


def merge_siblings(hits, join=True):
    """把"同一道题 + id 相邻"的块拼成一份资料。返回按名次排好的资料列表。

    返回每项：{pos, title, ids, text, score, source, n_merged}
      · pos      —— 这份资料的名次（= 组内最好的那条的名次，越小越靠前）
      · ids      —— 参与拼接的 chunk id（按原文顺序；出问题时靠它回查）
      · n_merged —— 由几块拼成（1 = 没拼上）

    join=False 时退化成"同一道题只留名次最好的那一条"，**生产不用**，
    只给 eval_context.py 做反面对照：证明"拼"比"丢"多留住了内容。
    """
    if not hits:
        return []

    # ⓪ 名次 = 按分数从高到低排的位置。这里自己排，**不依赖调用方传进来的顺序** ——
    #    少一个"必须排好序传进来"的隐性约定，就少一种静默出错的方式。
    #    （这条是离线自检用乱序输入当场测出来的：原来的写法会把名次算错。）
    # h = 一条命中（hit），形状 {"id","title","text","score","source"}
    hits = sorted(hits, key=lambda h: h["score"], reverse=True)

    # ① 按 title 分组 —— title 存的是原问题，就是"同一道题"的身份
    by_title = {}                           # {title: [(名次pos, 命中h), ...]}，同一道题归一堆
    for pos, h in enumerate(hits):          # pos = 名次，0 起（越小越靠前）
        by_title.setdefault(h["title"], []).append((pos, h))

    groups = []
    for title, members in by_title.items():  # members = 同一道题的所有命中 [(pos, h), ...]
        # ⚠️ 这里的 t 是元组 (pos, h)，【不是 title】—— 跟 _flat_title 的 t 同名不同义
        members.sort(key=lambda t: t[1]["id"])   # t[1]["id"] = chunk id；按它排 = 原文顺序

        # ② 组内切成若干"id 连续段"：只有差 1 才能拼。
        #    规则本身在 _id_runs 里（全项目唯一一份）；t[1]["id"] 是因为
        #    这里的元素是 (pos, h) 元组，不是裸的命中。
        runs = _id_runs(members, lambda t: t[1]["id"])

        for run in runs:                     # run = 一个 id 连续段
            hs = [h for _, h in run]                  # 从 (pos, h) 里取出命中 h；已按 id 排 = 原文顺序
            best_pos, best_h = min(run, key=lambda t: t[0])   # t=(pos,h)；取 pos 最小 = 名次最好那条
            groups.append({
                "pos": best_pos,
                "title": title,
                "ids": [h["id"] for h in hs],
                # 拼接按【原文顺序】而不是分数顺序 —— 同一道题的几段本来就有先后，
                # 打乱了模型会读到一段逻辑断裂的文字。
                "text": ("\n".join(h["text"] for h in hs) if join else best_h["text"]),
                "source": hs[0]["source"],
                "score": max(h["score"] for h in hs),
                "n_merged": len(hs),
            })

    groups.sort(key=lambda g: g["pos"])
    return groups


READ_DOC_MAX_CHARS = 6000     # read_document 一次最多带回多少字符


def assemble_document(chunks, budget=READ_DOC_MAX_CHARS):
    """把"同一道题的全部 chunk"还原成一篇完整资料。★ 纯函数：不碰库、不碰模型。

    【跟 merge_siblings 的分工】
      merge_siblings 处理【检索回来的候选】—— 分数是主角，拼接是副产品，
        所以它按分数排名次、按名次排序输出。
      assemble_document 处理【按 title 定向拉回来的全篇】—— **没有分数**，
        只有 id 顺序，所以它不做排名，只还原原文。

    【但"怎么切段"是同一条规则】—— 共用 _id_runs。
      ★ 绝不能改成"同 title 全拼"（文件头那三条警告说的就是这个）。
      ★ 缺号在这里的含义跟检索路上**不一样**，值得说清：
        这一路是按 title 查**全部** chunk，所以缺号只可能是"库里真没有"——
        而 120 篇随机抽样 + _chk_gap.py 那两个已知样本，实测 **n_runs 全是 1**，
        一次缺号都没撞上。所以这段是**防御性的**：留着不贵，真撞上就救命
        （焊起来 = 凭空造出一段不存在的连续性，而模型看不出来）。

    :param chunks: 同一道题的 chunk，每条只要 id/title/text 三个键
    :param budget: 字符上限；装不下的段**整段不装**（同 trim_by_blocks：不交半截）
    :return: None（输入为空）或 dict：
        title      —— 实际取用的那个 title（正常只有一个）
        text       —— 还原出来的正文，**段与段之间是两个换行**
        ids        —— 真正放进 text 的 chunk id（按原文顺序；出问题靠它回查）
        n_merged   —— 拼了几块
        n_runs     —— 返回了几段。★ >1 = **原文本身有缺段**（不是被预算截的）
        truncated  —— ★ 是否因为预算丢了内容（整段丢 或 第一段太长被硬截）
        n_titles   —— 调用方给了几个不同的 title（正常 =1）
    """
    if not chunks:
        return None

    # ① 防御：调用方本该只传一个 title 的 chunk。真混进来了就**挑条数最多的那个**
    #    （并列 → id 最小的），**绝不静默焊在一起** —— 那是文件头明令禁止的事。
    by_title = {}
    for c in chunks:
        by_title.setdefault(c.get("title", ""), []).append(c)
    title = min(by_title, key=lambda t: (-len(by_title[t]),
                                         min(c["id"] for c in by_title[t])))

    # ② 按 id 排 = 原文顺序（跟 merge_siblings 一样，**不依赖调用方传进来的顺序**）
    members = sorted(by_title[title], key=lambda c: c["id"])
    runs = _id_runs(members, lambda c: c["id"])

    # ③ 预算：按【段】装，装不下的段整段不装（跟 trim_by_blocks 同一个精神）。
    #    ★ 唯一的例外是**第一段就超预算** —— 这时不能什么都不给（用户点名要的就是这篇），
    #      硬截 + truncated，让调用方能如实告诉模型"这篇太长，只给了开头"。
    kept, used, truncated = [], 0, False
    for r in runs:
        piece = "\n".join(c["text"] for c in r)      # 段内：单换行（同一个自然段内被切开的）
        if used + len(piece) > budget:
            if not kept:                              # 第一段就放不下 → 硬截，但必须给
                piece = piece[:budget]
                kept.append((piece, r))
                used += len(piece)
            truncated = True                          # 整段丢 / 硬截，都算"被预算截了"
            break
        kept.append((piece, r))
        used += len(piece)

    return {
        "title": title,
        # ★ 段间两个换行：**不是装饰**。缺号那几段在原文里隔着东西，
        #   用单换行焊起来 = 拼出一段不存在的连续性（文件头那条警告）。
        "text": "\n\n".join(piece for piece, _ in kept),
        "ids": [c["id"] for _, r in kept for c in r],
        "n_merged": sum(len(r) for _, r in kept),
        "n_runs": len(kept),
        "truncated": truncated,
        "n_titles": len(by_title),
    }


def render_document_tool(doc):
    """把精读（read_document）回来的整篇渲染成喂给模型的文本。★ 纯函数。

    ★ 为什么不直接 render_context([doc])：
      模型刚才是**点名**要这一篇的 —— 得说清"这是全篇原文"，
      否则它会以为又检索了一遍，甚至以为还有"资料2"没给。
    ★ 两个标记必须翻译成人话：不解释的话，模型看到段与段之间空一行只会当成排版，
      而 `truncated` 更是完全看不见 —— 它会把"只给了开头"当成"全文就到这"。
      （这正是文件头那条警告要防的事：**别让模型看见一段不存在的连续性**。）
    """
    parts = [
        f"【工具 read_document 返回。《{_flat_title(doc['title'])}》的全篇正文，"
        f"已按原文顺序还原，共 {doc['n_merged']} 块】这是原文，不是检索片段。",
        render_piece(doc, 1),                 # doc 带 title/text，正是 render_piece 要的两个键
    ]
    if doc.get("n_runs", 1) > 1:
        parts.append(f"【注意】这篇在知识库里**本身**就分成 {doc['n_runs']} 段"
                     f"（中间的内容缺失，不是被截断的）。段与段之间的空行处就是缺口，"
                     f"不要把前后两段当成连续的读。")
    if doc.get("truncated"):
        parts.append("【注意】这篇太长，上面只给了前面一部分，不是全文。")
    return "\n".join(parts)


def trim_by_blocks(groups, budget):
    """按【整块】裁剪：从头装，装不下这一整块就停，剩下的一律丢掉。

    跟"字符硬截"的区别：字符截会把第 k+1 块从中间切断 ——
    半句话被当成一份完整资料喂给模型（C1-d 实测 3600 预算下 25 题里平均 9 题被切）。
    这里宁可丢掉后面几份，也不交半截。

    返回 (留下的资料, 丢了几份)。
    """
    kept, used = [], 0            # kept = 装下的资料；used = 已占用多少字符
    for k, g in enumerate(groups, start=1):   # g = 一份资料；k = 编号（算长度要和最终渲染同一口径）
        n = len(render_piece(g, k))           # n = 这一份渲染出来占多少字符
        if used + n > budget:
            break                 # 放不下这一整块 → 从这里起全部丢掉
        kept.append(g)
        used += n
    return kept, len(groups) - len(kept)


def recall_for(top_n=TOP_N):
    """要拼出 top_n 份资料，得喂给精排多少条候选。

    实测比例约 3.75 条/份（30 条 → 8 份），这里按 4 取整再兜一个 30 的下限：
    top_n 调到 5 也仍然召回 30 条 —— 因为碎片率是**题目本身的性质**，
    取少了照样拼不出 5 份完整的。
    """
    return max(MERGE_RECALL, int(top_n) * 4)


def build_context(hits, top_n=TOP_N, budget=None, join=True):
    """C1 的总入口：拼接 → 取前 top_n 份 → 按块裁剪。

    :param hits:   精排回来的候选（每条要带 id/title/text/source/score）
    :param top_n:  要几份资料（= 路由里那个 top_k 的新语义：几份，不是几条）
    :param budget: 字符预算；None = 不裁（由引擎自己的长度兜底机制管）
    :param join:   要不要跨 chunk 拼接。**生产永远用默认 True**；
                   False 是留给 eval_generation.py 的对照实验用的（"不拼"= C1 之前的行为），
                   这样尺子能量出"C1 到底改没改变回答质量"，而不用自己另写一份旧逻辑。
    :return: dict
        groups   —— 最终留下的资料（给前端展示用）
        context  —— 喂给模型的字符串
        n_hits   —— 进来几条候选
        n_groups —— 拼出来一共几份（未截断前）
        dropped  —— 一共丢掉几份（超出 top_n 的 + 预算装不下的）
        dropped_by_budget —— 其中**因为预算**丢掉的几份（这个数才是"预算够不够"的体温计）
    """
    all_groups = merge_siblings(hits, join=join)   # 拼出来的全部资料（可能多于 top_n 份）
    n_groups = len(all_groups)

    groups = all_groups[:top_n] if top_n else all_groups   # 只留前 top_n 份（None = 不截断）
    over_topn = n_groups - len(groups)             # 因为超出 top_n 而丢掉的份数

    dropped_by_budget = 0
    if budget is not None:
        groups, dropped_by_budget = trim_by_blocks(groups, budget)

    return {
        "groups": groups,
        "context": render_context(groups),
        "n_hits": len(hits),
        "n_groups": n_groups,
        "dropped": over_topn + dropped_by_budget,
        "dropped_by_budget": dropped_by_budget,
    }


# ============================================================================
#  自检：只验纯函数，不加载任何模型、不碰 Milvus
#  跑法：../venv/Scripts/python.exe context_builder.py
#  id 组合取自 probe_c1.py 跑出来的真实 id。
#  ⚠️ 2026-10-15 更正：id 是真的，但**不保证它们本来共享同一个 title** ——
#     尤其在补了 T1/T2 这种假 title 之后，用例测的是"切段规则"，不是"库里真有这么一篇"。
#     例：149708/149709 和 149729/149730 在真库里是**两个不同 title**（_chk_gap.py 查的），
#     所以"33658 那题两个相隔 20 的段"是个**合成**场景，不是真实案发现场。
# ============================================================================
def selftest():
    def H(cid, title, text, score):
        return {"id": cid, "title": title, "text": text, "source": "s", "score": score}

    fails = []

    def check(name, ok, extra=""):
        print(("  [OK]   " if ok else "  [FAIL] ") + name + ("" if ok else "  " + extra))
        if not ok:
            fails.append(name)

    cases = [
        # 166 那题：连号四块 → 合成 1 份
        ("连号 → 合成一份",
         [H(757, "T1", "a", .9), H(758, "T1", "b", .8), H(759, "T1", "c", .7), H(760, "T1", "d", .6)],
         [[757, 758, 759, 760]]),
        # 20937 那题：候选里缺 92624 → 必须断成两组
        # ★ 92624 **在库里是有的**（_chk_gap.py 实测），它只是没被检索回来。
        #   本条测的是"切段规则"，跟"库里缺不缺"无关 —— 断开的理由见文件头那段更正。
        ("缺号 → 断成两组",
         [H(92622, "T1", "a", .9), H(92623, "T1", "b", .8), H(92625, "T1", "c", .7), H(92626, "T1", "d", .6)],
         [[92622, 92623], [92625, 92626]]),
        # ★ 合成场景（不是真实案发现场）：两个相隔 20 的段 → 绝不能焊在一起。
        #   这几个 id 取自 probe_c1 的检索结果，但它们在真库里**分属不同的 title**
        #   （149708/149709 是一个 title，149729/149730 是另一个，见 _chk_gap.py）。
        #   所以"同一道题两段"是这里人为用 T1 造出来的 —— 测的是规则，不是数据。
        ("同题两段 → 不能焊",
         [H(149708, "T1", "a", .9), H(149709, "T1", "b", .8),
          H(149729, "T1", "c", .7), H(149730, "T1", "d", .6)],
         [[149708, 149709], [149729, 149730]]),
        ("不同题 → 各成一份",
         [H(1, "T1", "a", .9), H(2, "T2", "b", .8)], [[1], [2]]),
        ("乱序传入也要恢复原文顺序",
         [H(760, "T1", "d", .6), H(757, "T1", "a", .9), H(759, "T1", "c", .7), H(758, "T1", "b", .8)],
         [[757, 758, 759, 760]]),
    ]
    for name, hits, want in cases:
        got = [g["ids"] for g in merge_siblings(hits)]
        check(name, got == want, f"got={got} want={want}")

    # 拼接出来的文本必须是**原文顺序**，不是分数顺序
    hits = [H(760, "T1", "d", .6), H(757, "T1", "a", .9), H(758, "T1", "b", .8), H(759, "T1", "c", .7)]
    txt = merge_siblings(hits)[0]["text"]
    check(f"拼接文本按原文序（不是分数序）：{txt!r}", txt == "a\nb\nc\nd")

    # join=False 只留**名次最好**的那条，不是 id 最小的那条
    g = merge_siblings([H(760, "T1", "d", .6), H(757, "T1", "a", .99)], join=False)[0]
    check(f"join=False 留分数最高那条：{g['text']!r}", g["text"] == "a")

    # 按块裁剪永远不切碎
    gs = [{"title": "T", "text": "x" * 100}, {"title": "T", "text": "y" * 100},
          {"title": "T", "text": "z" * 100}]
    kept, lost = trim_by_blocks(gs, 250)
    check(f"按块裁剪：留 {len(kept)} 丢 {lost}，无半截块",
          len(kept) == 2 and lost == 1)

    # 溯源标的是 title，**不是** source；且标题里的换行被压平
    ctx = render_context([{"title": "海啸\n是怎么形成的", "text": "正文"}])
    check(f"溯源标 title 且压平换行：{ctx!r}",
          "海啸 是怎么形成的" in ctx and "s" != ctx and "【资料1｜出自问题：" in ctx)

    # 空 title 不能崩，也不能渲染出一个空的方括号
    ctx = render_context([{"title": "", "text": "正文"}])
    check(f"空 title 有兜底：{ctx!r}", "（未标注）" in ctx)

    # build_context：top_n 截断 + 预算裁剪，两个 dropped 分开记
    hits = [H(i, f"T{i}", "字" * 40, 1.0 - i * .01) for i in range(1, 11)]
    r = build_context(hits, top_n=8, budget=10 ** 6)
    check(f"build_context 取前 8 份：{len(r['groups'])}", len(r["groups"]) == 8)
    check(f"超出 top_n 的记进 dropped：{r['dropped']}", r["dropped"] == 2
          and r["dropped_by_budget"] == 0)
    r = build_context(hits, top_n=8, budget=200)
    check(f"预算不够时按块丢、不为 0 就说明预算卡住了："
          f"留 {len(r['groups'])} 丢 {r['dropped_by_budget']}",
          r["dropped_by_budget"] > 0 and len(r["groups"]) < 8)

    # build_context 的 join 开关（生产永远 True；False 只有 eval_generation.py 的对照组在用）
    hh = [H(100, "T1", "块一", .9), H(101, "T1", "块二", .8), H(102, "T1", "块三", .7)]
    rj = build_context(hh, top_n=8, budget=10 ** 6)                    # 默认 join=True
    rn = build_context(hh, top_n=8, budget=10 ** 6, join=False)
    check(f"join=True 三块拼一起：{rj['groups'][0]['text']!r}",
          rj["groups"][0]["text"] == "块一\n块二\n块三")
    check(f"join=False 只留最靠前那块：{rn['groups'][0]['text']!r}",
          rn["groups"][0]["text"] == "块一")
    check(f"join=False 组数/ids 不变（对照组只改正文，不改份数）：{rn['groups'][0]['ids']}",
          len(rn["groups"]) == 1 and rn["groups"][0]["ids"] == [100, 101, 102])

    # ---- assemble_document（精读路）----------------------------------------
    # 跟 merge_siblings 的区别：**没有分数**，输入是"按 title 定向拉回来的全篇"。
    def D(cid, title, text):
        return {"id": cid, "title": title, "text": text}

    d = assemble_document([D(760, "T1", "d"), D(757, "T1", "a"),
                           D(759, "T1", "c"), D(758, "T1", "b")])
    check(f"精读：乱序传进来也要还原原文序 {d['text']!r}", d["text"] == "a\nb\nc\nd")
    check(f"精读：连号算一段 → n_runs={d['n_runs']} 且没被截",
          d["n_runs"] == 1 and not d["truncated"] and d["n_merged"] == 4)

    # ★ 反面对照：缺号必须断开，绝不能焊成一段 —— 这是整个函数存在的理由
    d = assemble_document([D(92622, "T1", "a"), D(92623, "T1", "b"), D(92625, "T1", "c")])
    check(f"精读：缺号 92624 → 断成两段 n_runs={d['n_runs']}", d["n_runs"] == 2)
    check(f"精读：段间不是单换行焊上 {d['text']!r}", d["text"] == "a\nb\n\nc")

    # 相隔 20 的 33658 那题：两段都得在，但中间断开
    d = assemble_document([D(149708, "T1", "a"), D(149729, "T1", "b")])
    check(f"精读：相隔 20 也断段 n_runs={d['n_runs']} ids={d['ids']}",
          d["n_runs"] == 2 and d["ids"] == [149708, 149729])

    # 预算：装不下的**整段**丢（不交半截），并如实标 truncated
    d = assemble_document([D(1, "T", "x" * 100), D(2, "T", "y" * 100),
                           D(9, "T", "z" * 100)], budget=250)
    check(f"精读：预算装不下就整段丢 {d['text']!r}",
          d["text"] == "x" * 100 + "\n" + "y" * 100
          and d["n_runs"] == 1 and d["truncated"] and d["ids"] == [1, 2])

    # ★ 例外：第一段就超预算 → 硬截，但**必须给**（不能返回空）
    d = assemble_document([D(1, "T", "x" * 300)], budget=100)
    check(f"精读：第一段就超预算 → 硬截但要给", d["text"] == "x" * 100 and d["truncated"])

    # 调用方给错（混了多个 title）→ 取条数最多的，绝不静默焊
    d = assemble_document([D(1, "A", "a"), D(2, "A", "b"), D(3, "B", "c")])
    check(f"精读：混多 title → 取最多的那个 {d['title']!r}",
          d["title"] == "A" and d["n_titles"] == 2 and d["text"] == "a\nb")

    check("精读：空输入返回 None", assemble_document([]) is None)

    # ---- render_document_tool：给模型的文本 --------------------------------
    t = render_document_tool({"title": "海啸\n成因", "text": "正文",
                              "n_merged": 3, "n_runs": 1, "truncated": False})
    check(f"精读渲染：说得清是全文、且标题压平 {t!r}",
          "全篇正文" in t and "【资料1｜出自问题：海啸 成因】" in t
          and "3 块" in t and "【注意】" not in t)

    # ★ 两个标记必须翻译成人话 —— 不翻，模型会把缺段当排版、把截断当全文
    t = render_document_tool({"title": "T", "text": "a\n\nb",
                              "n_merged": 2, "n_runs": 2, "truncated": False})
    check(f"精读渲染：缺段要说成【本身】分段，不能跟截断混为一谈 {t!r}",
          "本身" in t and "不要" in t and "只给了前面" not in t)
    t = render_document_tool({"title": "T", "text": "a", "n_merged": 1,
                              "n_runs": 1, "truncated": True})
    check(f"精读渲染：截断必须说出来 {t!r}", "只给了前面一部分" in t and "不是全文" in t)

    print("\n" + ("全部通过" if not fails else f"失败：{fails}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
