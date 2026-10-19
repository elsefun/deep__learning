# -*- coding: utf-8 -*-
"""`list_topics` 工具的取数与渲染 —— 知识库的**目录**。

【这个工具挡的是什么】
    用户问「你这儿都有哪些海洋方面的资料」，模型**只能编** ——
    「我有海洋环流、珊瑚礁保护、深海采矿的资料」，听着都合理，库里可能根本没有。
    这正是「知识库 > 记忆 > 模型」那条铁律最容易被破的地方：
    本该最硬的事实来源，退化成了模型的想象。
    ⇒ 把"库里有什么"变成**查得到的**：查到的才算数。

【数据从哪来：离线挖一次，运行时只读】
    `data/kb_topics.json` 由 `_mine_topics.py`（嵌入+聚类）+ `_name_topics.py`（人工命名）
    离线生成。★ **运行时不聚类、不调模型、不碰 Milvus** —— 三个理由：
      ① 时算一次要嵌入 5 万条 title（十几秒）+ 聚类（几秒），每次提问都付不起
      ② 现算的后果更糟：**用户问两次得到两份不一样的清单**，那清单本身又变成了编造物 ——
         这个工具的全部意义就是"清单是固定的、可核对的"
      ③ 主题名必须**人工看过**才算数（机器只会给一堆"这 843 条彼此很像"）

【★ 语料是中英对照的（挖的时候查明的）】
    50,228 条 = 24,963 个中文问题 + 25,130 个英文问题，几乎每个问题两份。
    所以"问题数"只报**中文侧**的实数：
      · 报总和（×2）是估算，估算值写进"事实来源"里就违背了本模块的存在理由；
      · 中文数是我真正数出来的，一个不多一个不少。
    英文那半在表头提一句就够 —— 模型需要知道"问英文也有东西"，但不需要一个小数点。

【为什么主题数是 30 而不是 5000】
    粒度是**给人用的**。太细（几千类）等于没分类；太粗（"海洋科学"一类）等于没说。
    30~50 是路线图定的区间，实际落在 30。

用法（本模块是纯模块：不 import main_web、不连库、不加载模型、不读环境变量）：
    from core import kb_topics
    topics, note = kb_topics.list_topics()      # 失败时 topics 为 None、note 是人话
    text = kb_topics.render_topics_tool(topics) # 纯函数，喂给模型的就是它
"""
import io
import json
from pathlib import Path

# ★ 2026-10-18 目录整理：本文件搬进了 core/，data/ 仍在项目根 —— 必须往上退一级
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOPICS_JSON = ROOT / "data" / "kb_topics.json"

# ★ 喂养给模型的目录有**硬上限**。它不是免费的：
#   `RAG_CONTEXT_BUDGET` 云端是 12000 字符。★ 但跟记忆/画像不同：list_topics 被路由到时，
#   上下文里**没有东西跟它抢**（这一轮不检索，跟 read_document 一样），
#   所以它敢用 2400（read_document 的预算是 6000）。
TOPICS_MAX_CHARS = 2400
DROP_NOTE_RESERVE = 120        # 给"目录被截断"那句提示留的固定额度（见 render 里那段注释）

_CACHE = None          # 进程内缓存：文件是静态的，读一次就够（跟 memory_store 的启动加载同理）


def list_topics():
    """读目录。返回 (topics, note)。

    形状照 `read_document` 的 (doc, note) 来：
      topics —— 成功时是 `kb_topics.json` 整个文档（含 topics 列表和几个计数）
                失败时 None。
      note   —— 失败原因（**人话，能直接喂给模型看**）。成功时 ""。

    ★ 失败**不抛异常**：这个函数跑在一轮问答的中间，
      一个静态文件读不到就把整轮请求炸掉，代价远大于"这一轮没目录"。
      这跟 `MemoryStore`/`SessionStore` 的启动加载是同一个态度（失败只 print、不抛）。
    """
    global _CACHE
    if _CACHE is not None:
        return _CACHE, ""
    try:
        doc = json.load(io.open(TOPICS_JSON, encoding="utf-8"))
    except FileNotFoundError:
        # ★ 这是**部署错误**不是运行错误（文件是随代码走的），所以要说清怎么修。
        #   note 是模型唯一的纠正依据，必须是人话（同 read_document 那条规矩）。
        print(f"[kb_topics] ✗ 没找到 {TOPICS_JSON}，list_topics 不可用。"
              f"先跑 _mine_topics.py 再跑 _name_topics.py 生成它。")
        return None, "知识库目录还没生成（离线主题表文件不存在）。"
    except Exception as e:
        print(f"[kb_topics] ✗ 读目录失败：{e!r}")
        return None, f"知识库目录读取失败：{e}"

    ts = doc.get("topics") or []
    if not ts:
        print("[kb_topics] ✗ 目录是空的")
        return None, "知识库目录是空的。"
    _CACHE = doc
    return doc, ""


def render_topics_tool(doc):
    """把目录渲染成喂给模型的文本。★ 纯函数 —— 不读盘、不查库，好白盒测。

    ★ 三条限定少一条都会出事（对照引擎里 `_memory_block` 那三条）：
      ① **这是目录，不是知识**。只有方向名和问题数，一个字正文都没有。
         不钉死这句，模型会拿"深海矿产与多金属结核"这个**方向名**当内容去答
         —— 它看起来太像一个知识点了。
      ② **只有 30 类，粒度粗** ⇒ ★**没列出来 ≠ 库里没有**。
         不钉死这句，用户问一个细题目（"菱锰矿怎么形成"），模型会说"我们库里没有"，
         而库里可能有一堆 —— 这是**工具自己造出来的假否定**，比编造更难发现，
         因为它听起来像"我查过了"。
      ③ **问题数只表示多寡，不表示相关度**。不钉死这句，模型会按数字大小排序来推荐，
         把"这题我们资料最多"说成"这题最重要"。
    """
    topics = doc["topics"]
    total = doc.get("n_cn") or sum(t["n"] for t in topics)

    head = (f"【工具 list_topics 返回。这是知识库的**目录**，"
            f"只有方向名和问题数，**一个字正文都没有**】\n"
            f"知识库共 {total} 个中文问题（每个问题另有英文对照版本），分 {len(topics)} 个方向：")

    tail = ["【★ 三条必须记住 —— 这是目录不是答案】",
            "1. 上面只有**方向名**，没有正文。要真内容，用 search_knowledge 检索，"
            "或用 read_document 读整篇。**不许**拿方向名当知识来回答。",
            "2. ★ 这只分了 30 个大方向，**粒度很粗**。用户问的东西没出现在上面，"
            "**不等于知识库里没有** —— 那只是说明它属于某个更大的方向。"
            "该检索还是要检索，不许因为目录里没写就回答『没有相关资料』。",
            "3. 问题数只说明这一类资料**多寡**，**不说明**哪个方向更重要或跟本轮问题更相关。"]

    # ★ 超预算就从**最小**的主题开始丢 —— 目录的价值在"覆盖到"，先保住大的那批。
    #   丢了必须**说出来**，不能悄悄截断：
    #   模型会把"只列了 25 类"当成"库里只有 25 类"，那正好踩中限定②那个坑。
    #   ★ 预算要把**头尾也算进去** —— 第一版只拿 head 当起点，结果正文 2000 字、
    #     加上尾注实际 2242，硬上限等于没生效（尾注有 600 字，不是小数）。
    #   ★ 预算要把**头尾也算进去** —— 第一版只拿 head 当起点，结果正文 2000 字、
    #     加上尾注实际 2242，硬上限等于没生效（尾注有 600 字，不是小数）。
    #     所以先给"截断提示"留一份固定额度，再单趟分配，不来回迭代。
    room = TOPICS_MAX_CHARS - len(head) - len("\n".join(tail)) - DROP_NOTE_RESERVE - 2
    lines, used, shown = [], 0, 0
    for t in topics:
        ln = f"  {t['id']}. {t['name']}（{t['n']} 个问题）\n      例：{t['eg']}"
        if used + len(ln) + 1 > room:
            break
        lines.append(ln)
        used += len(ln) + 1
        shown += 1

    n_drop = len(topics) - shown
    note = ([f"【注意】目录太长，上面只列了前 {shown} 个方向（按资料多少排序），"
             f"后面 {n_drop} 个较小的没列出来 —— **没列不等于没有**。"] if n_drop else [])
    return "\n".join([head] + lines + [""] + note + tail)
