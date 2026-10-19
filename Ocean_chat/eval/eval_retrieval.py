# -*- coding: utf-8 -*-
"""
评测脚本（第一阶段）：只量"检索命中率"，不加载生成模型，不依赖 LLM 裁判。

怎么测
-------
给每条评测题，去知识库搜最像的 8 段资料（top-8，和线上 main_web 一致），
看这 8 段里有没有"这道题本该命中那条问答"——有就是检索答对了。

术语
-----
gold / gold_title : 一条题的"标准答案"。造评测题时每道题都锚定原始语料某一行(idx)，
                    那一行问答的"原问题文本"就叫 gold_title。检索召回里出现了它，就算对。
hit@k            : 前 k 名检索结果里包含 gold 的题数占比。hit@1=第1名就对；hit@8=前8有就行。
rank / 名次       : gold 出现在第几名的位置（1 开始）。前 8 名都没有 = 未命中。

用法
-----
在 Ocean_chat 目录下运行（因为 milvus_lite.db 用的是相对路径 ./）：
    ../venv/Scripts/python.exe eval_retrieval.py
    ../venv/Scripts/python.exe eval_retrieval.py hard          # 难题集
    ../venv/Scripts/python.exe eval_retrieval.py hard --bm25-pool 20   # 加跑 E 路（B1 复活赛）
                                                                       # 需要先 python bm25.py full --field title

★ 不写 --bm25-pool 时 E 路完全不跑，输出和以前**逐字一致**（老数字可比）。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线：绝不联网 HuggingFace
import csv
import io
import json
import pickle
import sys
from difflib import SequenceMatcher
from pathlib import Path

# ============ 文件都在哪：全部锚定"本脚本所在文件夹"，跟从哪启动无关 ============
HERE = Path(__file__).resolve().parent.parent                 # 本脚本所在的绝对路径文件夹
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"    # 原始语料：运行时按行号 idx 取 gold_title
RERANK_CACHE = HERE / "huggingface_cache"              # 模型缓存（跟 bge 同一个，F 盘）

# ============ 评测集：两份，靠命令行参数选（D1 加的）============
#     python eval_retrieval.py          → 旧 25 题（★ 冻结的基线，格式和数字都别动）
#     python eval_retrieval.py hard     → 难题集 eval_set_hard.jsonl（D1 新建）
# 两份**互不覆盖**结果 CSV —— 照 eval_generation.py 的 tag 做法，
# 否则跑难题集会把 25 题那份真实结果冲掉（这个坑项目已经踩过一次）。
EVAL_SETS = {
    "":     ("eval_set.jsonl",      "eval_result_retrieval.csv"),
    "hard": ("eval_set_hard.jsonl", "eval_result_retrieval_hard.csv"),
}
EVAL_SET = HERE / "eval" / "eval_set.jsonl"                     # 缺省值；main() 会按参数覆盖
OUT_CSV = HERE / "eval" / "eval_result_retrieval.csv"

# ============ 两个可调旋钮 ============
TOP_K = 8        # 搜前几名？跟线上 main_web 的 limit=8 一致，测的是真实行为
RELAX_SIM = 0.85 # 宽松判定的标题相似度下限：>= 0.85 就当作"同一道题"
RECALL = 30      # 每条向量路的召回深度：A/B/C 只取前8看；D(rerank) 在全部 RECALL 上精排
RERANK_INCLUDE_TITLE = True   # 喂给 reranker 时是否把 chunk 标题(原问题)拼在正文前（实测能治邻题降位）

# ★ E 路（B1 复活赛）：在 D 的候选池里**补**上 title 版 BM25 的前 N 条，再一起精排。
#   0 = 关（默认就关：跑之前先建索引 python bm25.py full --field title）。
#   命令行覆盖：python eval_retrieval.py hard --bm25-pool 20
BM25_POOL = 0


def load_eval_set(path=None):
    """读取评测题文件：jsonl 格式，每行一条题。

    旧格式（25 题）：{idx, lang, topic, question}      —— 单个 gold
    新格式（难题集）：{idxs: [...], lang, type, topic, question, note} —— 一组 gold
    两种都吃，靠 gold_idxs() 归一化（这么设计是为了**旧的 25 题一个字都不用改**）。
    """
    rows = []
    for line in io.open(path or EVAL_SET, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def gold_idxs(row) -> list:
    """把两种 gold 写法归一化成 list：{"idx": 166} → [166]；{"idxs": [166, 13777]} → [166, 13777]。

    ★ 为什么要归一化而不是写两套逻辑：多 gold 是后加的，但**旧的 25 题是冻结的基线**，
    动它的格式等于让所有历史数字（48/84、76/96、96/100/100）失去可比性。
    在入口处统一，下游就只有一个形状。
    """
    if "idxs" in row:
        return list(row["idxs"])
    return [row["idx"]]


def load_gold_title(idx: int, kb) -> str:
    """按行号 idx 从原始语料取出该问答的"原问题文本"，当作 gold_title。

    为什么不把 gold_title 直接手打进评测文件？
    手抄中文容易错一个字就比不上，运行时从原始语料现取最精确。
    """
    return kb[idx]["conversations"][0]["value"].strip()


def load_gold_titles(idxs, kb) -> list:
    """一组 idx → 一组 gold_title（多跳题要几个 gold 就有几个）。

    ⚠️ `idx` 是【0 基数组下标】，不是语料里的 `id` 字段（`kb[166]["id"] == 167`，差 1）。别混用。
    """
    return [load_gold_title(i, kb) for i in idxs]


def text_similarity(a: str, b: str) -> float:
    """两个字符串有多像？返回 0~1，1 = 一字不差，0 = 毫无关系。

    SequenceMatcher(None, a, b).ratio() 是 Python 标准库 difflib 提供的文本相似算法：
    把两段文字按字符片段逐个比对，算出"重叠部分占两者总长度的比例"。
    这里只用来判断：两个标题是不是同一道题、只是表述略有出入。
    """
    return SequenceMatcher(None, a, b).ratio()


def find_gold_ranks(retrieved_titles: list, gold_titles: list):
    """核心判定（多 gold 版）：**每一个** gold 各自排第几名？

    返回 (strict_ranks, relaxed_ranks)，两个 list 长度都等于 len(gold_titles)，
    元素是 int（名次，1 开始）或 None（没进 top-k）。

    严格名次 : 第几名开始出现标题 和 gold 一字不差
    宽松名次 : 第几名开始出现标题 和 gold 高度相似(>=0.85)或互相包含
               —— 兜底"知识库去重后只剩同义改写版"造成的假阴性

    ★ 和旧版唯一的实质区别，也是这次改造最关键的一行：**不能 early-break**。
    旧版"两个名次都找到就 break"对单 gold 是对的；换成多 gold 后，
    找到第一个 gold 就收工 → **判不出"最后一个 gold 在不在 top-8"** → all@k 全错。
    现在 break 退到**每个 gold 内部**：这一个 gold 的两个名次都找到了，才换下一个。
    """
    strict_ranks, relaxed_ranks = [], []
    for gold_title in gold_titles:                           # 每个 gold 都要单独扫一遍
        strict_rank, relaxed_rank = None, None
        for j, retrieved_title in enumerate(retrieved_titles):   # 从第 1 名(下标0)往后逐个看
            if strict_rank is None and retrieved_title == gold_title:
                strict_rank = j + 1                          # 下标 j 是第 j+1 名
            if relaxed_rank is None and (
                    retrieved_title == gold_title                        # 一字不差
                    or text_similarity(retrieved_title, gold_title) >= RELAX_SIM  # 高度相似
                    or (gold_title and (gold_title in retrieved_title or retrieved_title in gold_title))):
                relaxed_rank = j + 1                         # 一个包含另一个也算
            if strict_rank is not None and relaxed_rank is not None:
                break                                        # 这一个 gold 找齐了，换下一个
        strict_ranks.append(strict_rank)
        relaxed_ranks.append(relaxed_rank)
    return strict_ranks, relaxed_ranks


def find_gold_rank(retrieved_titles: list, gold_title: str):
    """★ 单 gold 版 —— **签名和返回值一个字都没变**，因为 bm25.py 的 cmd_probe 还在 import 它。

    现在是 find_gold_ranks 的薄封装，不是另一份实现（两份实现必然漂移）。
    """
    strict_ranks, relaxed_ranks = find_gold_ranks(retrieved_titles, [gold_title])
    return strict_ranks[0], relaxed_ranks[0]


def all_rank(ranks: list):
    """一组名次 → "全部命中"的名次。

    全部 gold 都进了 top-k 才返回**最差**的那个名次；只要有一个没进就返回 None。
    为什么取最差而不是平均：多跳题要"拿全"才算成功 —— 拿到 2/3 份资料，
    回答照样是缺的。取 max 正好表达"最后一个到位的 gold 排第几"。

    ★ 单 gold 时 all_rank([r]) == r **是数学恒等** ——
    所以旧 25 题的 all@k 必然逐题等于 hit@k。这条恒等式就是改造的反面对照（见 selftest）。
    """
    if not ranks:
        return None
    if any(r is None for r in ranks):
        return None
    return max(ranks)


def recall_at(ranks: list, k: int) -> float:
    """top-k 里拿到了几分之几的 gold。

    和 all@k 的分工：all@k 是"拿全了没"（0 或 1），recall@k 是"拿了多少"（0~1）。
    多跳题上这两个数的差特别有信息量 —— 见下面的用法说明。
    """
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


# ============ 自检：纯逻辑，不加载任何模型（一秒跑完）============
# 为什么要单独有一个：多 gold 这次改造最容易坏的地方是 **early-break**，
# 而它坏掉之后 —— **单 gold 的旧 25 题照样全绿**（单 gold 时早退本来就是对的）。
# 也就是说：只跑旧题，**根本发现不了这个 bug**。所以这条断言必须单独钉死。
#      ../venv/Scripts/python.exe eval_retrieval.py selftest
def selftest():
    fails = []

    def check(name, cond, extra=""):
        print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))
        if not cond:
            fails.append(name)

    A, B, C, D = "温跃层是什么", "上升流的成因", "潮汐的类型", "海浪的破碎机制"
    t3 = [A, B, C]

    # ---- 1. 旧签名行为不变（bm25.py 的 cmd_probe 还在 import find_gold_rank）----
    check("单 gold：排第 1 名 → (1,1)", find_gold_rank(t3, A) == (1, 1),
          f"得到 {find_gold_rank(t3, A)}")
    check("单 gold：排第 3 名 → (3,3)", find_gold_rank(t3, C) == (3, 3),
          f"得到 {find_gold_rank(t3, C)}")
    check("单 gold：没命中 → (None,None)", find_gold_rank(t3, "不存在的问题") == (None, None),
          f"得到 {find_gold_rank(t3, '不存在的问题')}")

    # ---- 2. 宽松判定的两条兜底路径（高相似 / 互相包含）----
    check("宽松：gold 是检索标题的超串", find_gold_rank([A, B], A + "呢")[1] == 1)
    check("宽松：gold 是检索标题的子串", find_gold_rank([A, B], A[:4])[1] == 1)

    # ---- 3. ★★ 多 gold 且不许 early-break（本次改造的核心风险）----
    #   gold = [A(第1名), C(第3名)]。若把旧的 break 直接留在外层循环上，
    #   找到 A 就收工 → C 的名次永远查不到 → all@k 会算成"全部命中"（假绿）。
    sr, rr = find_gold_ranks(t3, [A, C])
    check("★★多 gold 不早退：严格名次 [1, 3]", sr == [1, 3], f"得到 {sr}")
    check("★★多 gold 不早退：宽松名次 [1, 3]", rr == [1, 3], f"得到 {rr}")
    sr, _ = find_gold_ranks(t3, [A, D])
    check("多 gold：缺一个 → [1, None]", sr == [1, None], f"得到 {sr}")
    check("多 gold：返回长度 == gold 数", len(find_gold_ranks(t3, [A, B, C])[0]) == 3)

    # ---- 4. ★ 恒等式：单 gold 时 all_rank([r]) == r ----
    #   这条成立 ⇒ 旧 25 题的 all@k 必然逐题等于 hit@k ⇒ 改造没动老口径。
    vals = (None, 1, 2, 5, 8)
    check("★恒等式：单 gold 时 all_rank([r]) == r",
          all(all_rank([x]) == x for x in vals),
          f"{[all_rank([x]) for x in vals]} vs {list(vals)}")

    # ---- 5. all_rank 多 gold ----
    check("all_rank：全命中 → 取最差名次", all_rank([1, 3, 7]) == 7, f"得到 {all_rank([1,3,7])}")
    check("all_rank：有一个没进 → None", all_rank([1, None, 7]) is None)
    check("all_rank：空列表 → None", all_rank([]) is None)

    # ---- 6. recall_at ----
    check("recall_at：3 个里 2 个进 top-3", abs(recall_at([1, 2, 9], 3) - 2 / 3) < 1e-9,
          f"得到 {recall_at([1,2,9],3)}")
    check("recall_at：全没进 → 0.0", recall_at([None, None], 8) == 0.0)
    check("recall_at：空 → 0.0", recall_at([], 8) == 0.0)

    # ---- 7. gold_idxs：两种格式归一化 ----
    check("gold_idxs：老格式 {idx:166} → [166]", gold_idxs({"idx": 166}) == [166])
    check("gold_idxs：新格式 {idxs:[1,2]} → [1,2]", gold_idxs({"idxs": [1, 2]}) == [1, 2])
    check("gold_idxs：单元素新格式 → 长度 1", gold_idxs({"idxs": [7]}) == [7])

    print(f"\n自检：{'全部通过' if not fails else str(len(fails)) + ' 项失败'}")
    return len(fails)


def main():
    global EVAL_SET, OUT_CSV, BM25_POOL           # 声明：下面要改这三个【模块级】变量
    # ---------- 第零步：选评测集（D1 加的；缺省 = 旧 25 题，行为不变）----------
    argv = sys.argv[1:]                           # 命令行参数列表。[1:] 跳过脚本名自己
    # --bm25-pool N：E 路补料条数（不写 = 0 = 不跑 E 路，输出跟以前一模一样）
    if "--bm25-pool" in argv:                     # 命令行里出现这个开关了吗
        j = argv.index("--bm25-pool")             # 它在第几个位置（找不到会抛异常）
        if j + 1 < len(argv):                     # 后面还跟着词吗？防 ["--bm25-pool"] 光杆没带值
            BM25_POOL = int(argv[j + 1])          # 下一个词就是条数，字符串转整数
        argv = argv[:j] + argv[j + 2:]            # 把开关+它的值一起删掉（前段和后段拼起来）
    tag = argv[0].strip().lower() if argv else "" # 首个词=评测集名，去空格+转小写；argv 空就取""（防越界）
    if tag not in EVAL_SETS:                      # tag 不认识就别往下跑，免得静默测错题
        print(f"未知评测集 {tag!r}。可选：" +         # !r = 带引号打印，不这样的话空串看不出来
              "、".join(f"{k or '(留空)'} → {v[0]}" for k, v in EVAL_SETS.items()))
              # ↑ 遍历表，每项拼成 "hard → eval_set_hard.jsonl"，再用"、"连成一句
        raise SystemExit(2)                       # 退出码 2 = 参数错误（约定俗成）
    set_name, csv_name = EVAL_SETS[tag]           # 元组解包：一行拆成两个变量
    EVAL_SET = HERE / set_name                    # pathlib 里 / 是【拼路径】，不是除法
    OUT_CSV = HERE / csv_name                     # 同上：结果 CSV 的完整路径
    if not EVAL_SET.exists():
        print(f"找不到评测集 {EVAL_SET.name} —— 难题集还没造？见 记忆与Agent_路线图.md 的 D1")
        raise SystemExit(2)

    # ---------- 第一步：读评测题 + 读原始语料，给每道题锚定 gold ----------
    rows = load_eval_set(EVAL_SET)              # 读评测题文件（jsonl 一行一题）→ list[dict]
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))   # 整个原始语料读进内存（下面按行号取原问题）
    for row in rows:                            # ★ row 是字典，改它就是改 rows 里那一个（原地改）
        row["gold_idxs"] = gold_idxs(row)       # 补上"这题的 gold 行号列表"（旧题 1 个，新题可能多个）
        row["gold_titles"] = load_gold_titles(row["gold_idxs"], kb)   # 拿行号去语料里取出原问题文本
        row["gold_title"] = row["gold_titles"][0]   # 再单独存第一个，给还在读旧字段的诊断脚本用
    n_gold = sum(len(r["gold_titles"]) for r in rows)   # 所有题的 gold 加起来（下面用来判断有没有多跳）
    print(f"评测集 {set_name}：{len(rows)} 条题 / {n_gold} 个 gold"   # 报一下这次量的是哪套、多大
          f"（{'单跳' if n_gold == len(rows) else '**含多跳**'}）")   # gold数==题数 → 全单跳；否则含多跳

    # ---------- 第二步：加载 embedding 模型 + 连 milvus（复用你生产用的 OREantest） ----------
    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, rrf_fuse_lists)
    my_embedding = load_embedding()                # bge 向量模型（只加载它，不加载 qwen 生成模型）
    client = init_milvus_lite()                    # 连本地 milvus_lite.db（连哪个集合由 BUILD_TAG 决定）
    collection_name = COLLECTION_NAME              # 尺子量哪个库，跟着 BUILD_TAG 走

    # ---------- 第二步半：可选加载 BM25 索引 + reranker（各自的路才需要，缺失就跳过） ----------
    # bm25：C 路（B1，实测不采用，仍保留看变化）；reranker：D 路（B2，当前主角）
    bm_index = None
    from core import bm25 as bm25_mod
    bm_path = bm25_mod.index_path(collection_name)
    if bm_path.exists():
        with open(bm_path, "rb") as f:
            bm_index = pickle.load(f)
        print(f"已载入 BM25 索引：{bm_path.name}（文档 {bm_index['N']} 篇，词表 {len(bm_index['postings'])} 个）")
    else:
        print(f"未找到 BM25 索引 {bm_path.name}，本次跳过 C 路（如要量：python bm25.py full）")

    # E 路要的是**建在 title 上**的那份索引（另一份文件，B1 复活赛改建的）
    bm_title_index = None
    if BM25_POOL > 0:
        bt_path = bm25_mod.index_path(collection_name, "title")
        if bt_path.exists():
            with open(bt_path, "rb") as f:
                bm_title_index = pickle.load(f)
            print(f"已载入 title 版 BM25 索引：{bt_path.name}"
                  f"（文档 {bm_title_index['N']} 篇）→ E 路每次补料 {BM25_POOL} 条")
        else:
            # 不静默降级：说了要跑 E 路却没索引，必须让人看见"这次其实没量到"
            print(f"⚠️ 找不到 title 版 BM25 索引 {bt_path.name} → E 路跳过（输出里不会有 E 列）")
            print(f"   先建：python bm25.py full --field title   （要关掉网页，Milvus 独占锁）")

    reranker = None
    try:
        import torch
        from sentence_transformers import CrossEncoder
        r_dev = "cuda" if torch.cuda.is_available() else "cpu"
        reranker = CrossEncoder("BAAI/bge-reranker-v2-m3",
                                cache_folder=str(RERANK_CACHE),
                                max_length=512, device=r_dev)
        print(f"已载入 reranker：bge-reranker-v2-m3（{r_dev}，B2 精排用）")
    except Exception as e:
        print(f"reranker 加载失败，本次跳过 D 路：{e}")

    # 25 道题一次全转向量
    questions = [row["question"] for row in rows]
    embs = get_batch_embedding(questions, my_embedding)

    # 检索参数。metric_type="IP" = 内积（向量归一化后等价余弦）；nprobe=8 = 探测几个聚类簇
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}

    # ---------- 第三步：逐道题检索，判定 gold 排第几名（五种方式一次全量，方便对比） ----------
    # A  = content 单路（A4 基线）
    # B  = content + question(title_vector) 双路 RRF（A5，线上）
    # C  = content + question + BM25 三路 RRF（B1，实测不采用）
    # D  = 两路各召回 RECALL 条合成候选池 → reranker 精排 → 取前8（B2，当前主角）
    # E  = D 的池子里再补上 title 版 BM25 的前 N 条 → 同样精排（B1 复活赛，--bm25-pool 才开）
    def new_stats():
        # strict / relaxed：旧的两个口径，**保持原样**（旧题的输出要一字不变）
        # all     ：★ D1 加的 —— 一组 gold 全部进 top-k 才算命中（多跳必须"拿全"）
        # recall  ：★ D1 加的 —— top-k 里拿到几分之几的 gold（累加，最后除以题数）
        return {"strict": [0] * (TOP_K + 1), "relaxed": [0] * (TOP_K + 1),
                "all": [0] * (TOP_K + 1), "recall": [0.0] * (TOP_K + 1)}

    stats_content, stats_rrf, stats_bm25, stats_rerank = new_stats(), new_stats(), new_stats(), new_stats()
    stats_bm25pool = new_stats()   # ★ E 路：D + BM25 只补料（B1 复活赛）
    per_row = []   # 每道题一行 dict，打印/对比/落盘都从这取

    def record(stats, strict_rank, relaxed_rank, ranks=None):
        """把一道题的名次记进某个统计dict：前1/3/5/8名内命中就 +1。

        strict_rank / relaxed_rank 用的是**第一个 gold**（旧题只有一个，所以就是它）
        —— 这样旧 CSV 列的含义完全没变。
        ranks 是这一题**全部** gold 的名次列表，all / recall 两个新口径从它算。
        """
        ar = all_rank(ranks) if ranks else None
        for k in (1, 3, 5, 8):
            if strict_rank is not None and strict_rank <= k:
                stats["strict"][k] += 1
            if relaxed_rank is not None and relaxed_rank <= k:
                stats["relaxed"][k] += 1
            if ar is not None and ar <= k:
                stats["all"][k] += 1
            if ranks:
                stats["recall"][k] += recall_at(ranks, k)

    def flat(hits):
        """把 client.search 返回的原始 hit 摊平成 dict 列表：只留 rrf_fuse_lists 要的字段。"""
        return [{"id": h["id"],
                 "title": h["entity"].get("title", ""),
                 "text": h["entity"].get("text", ""),
                 "source": h["entity"].get("source", "")} for h in hits]

    for i, row in enumerate(rows):
        emb = embs[i]
        golds = row["gold_titles"]     # ★ 一组 gold（旧题长度恒为 1）—— 别再假定只有一个

        # 两条向量路各召回 RECALL 条（A/B/C 只取前 TOP_K，D 用全部 RECALL 做池）
        res_c = client.search(collection_name=collection_name, data=[emb],
                              anns_field="vector", search_params=search_params,
                              limit=RECALL, output_fields=["text", "source", "title"])
        res_q = client.search(collection_name=collection_name, data=[emb],
                              anns_field="title_vector", search_params=search_params,
                              limit=RECALL, output_fields=["text", "source", "title"])
        content_all, q_all = res_c[0], res_q[0]
        content_flat = flat(content_all[:TOP_K])
        q_flat = flat(q_all[:TOP_K])

        # BM25 路（C 用；top-8）
        if bm_index is not None:
            bm_flat = bm25_mod.bm25_hits(client, collection_name, bm_index,
                                         row["question"], top_k=TOP_K)
        else:
            bm_flat = []

        # ---- A) 纯 content 单路 ----
        c_sr, c_rr = find_gold_ranks([h["title"] for h in content_flat], golds)
        c_strict, c_relaxed = c_sr[0], c_rr[0]      # 第一个 gold 的名次：旧 CSV 列沿用这个
        record(stats_content, c_strict, c_relaxed, ranks=c_sr)

        # ---- B) content + question 双路 RRF（等价于 OREantest.rrf_search）----
        fused2 = rrf_fuse_lists([content_flat, q_flat], top_k=TOP_K)
        r_sr, r_rr = find_gold_ranks([h["title"] for h in fused2], golds)
        r_strict, r_relaxed = r_sr[0], r_rr[0]
        record(stats_rrf, r_strict, r_relaxed, ranks=r_sr)

        # ---- C) content + question + BM25 三路 RRF（B1，仅记录）----
        bm_s = bm_r = None
        bm_sr = None
        if bm_index is not None:
            fused3 = rrf_fuse_lists([content_flat, q_flat, bm_flat], top_k=TOP_K)
            bm_sr, bm_rr = find_gold_ranks([h["title"] for h in fused3], golds)
            bm_s, bm_r = bm_sr[0], bm_rr[0]
            record(stats_bm25, bm_s, bm_r, ranks=bm_sr)

        # ---- D) rerank：两路 RECALL 合成候选池，交叉编码器精排取前8（B2）----
        d_s = d_r = None
        d_sr = None        # ★ 必须初始化：不跑 rerank 时下面 per_row 会引用它
        if reranker is not None:
            pool = {}   # {id: {title,text}} 两路按 id 去重合并
            for h in list(content_all) + list(q_all):
                if h["id"] not in pool:
                    pool[h["id"]] = {"title": h["entity"].get("title", ""),
                                     "text": h["entity"].get("text", "")}
            items = list(pool.items())
            if items:
                # 每个候选喂给 reranker 的文本：可选只读正文，或"标题(原问题)+正文"。
                # 标题几乎就是该 QA 的标准问法 → 和用户提问天然吻合，能纠正"邻题正文更高分"的误判。
                if RERANK_INCLUDE_TITLE:
                    pairs = [(row["question"], (ent["title"] + "\n" + ent["text"])) for _, ent in items]
                else:
                    pairs = [(row["question"], ent["text"]) for _, ent in items]
                raw = reranker.predict(pairs)                 # 每对打一个相关分
                scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
                ranked = [ent for (_, ent), _ in
                          sorted(zip(items, scores), key=lambda t: t[1], reverse=True)][:TOP_K]
                d_sr, d_rr = find_gold_ranks([ent["title"] for ent in ranked], golds)
                d_s, d_r = d_sr[0], d_rr[0]
                record(stats_rerank, d_s, d_r, ranks=d_sr)

        # ---- E) D + BM25 只补料不投票（B1 复活赛）----
        # 跟 D 唯一的差别：候选池里**多塞了** title 版 BM25 的前 N 条，然后同样过一次 reranker。
        # BM25 不参与名次、不投票 —— 它只负责"把向量没看见的条目送到精排面前"。
        # 所以 E 比 D 差 = BM25 补进来的都是垃圾（把好条目挤了出去）；
        #  E 比 D 好 = 补进来的是向量真漏掉的正确答案。这个对比就是这一路的全部意义。
        e_s = e_r = None
        e_sr = None
        e_added = 0
        if reranker is not None and bm_title_index is not None:
            pool = {}
            for h in list(content_all) + list(q_all):
                if h["id"] not in pool:
                    pool[h["id"]] = {"title": h["entity"].get("title", ""),
                                     "text": h["entity"].get("text", "")}
            n_vec = len(pool)
            # 补料：BM25 命中 → 换成 Milvus 里的 id → 池子里没有的才加
            bm_top = bm25_mod.full_search(bm_title_index,
                                          bm25_mod.tokenize(row["question"]), top_k=BM25_POOL)
            bm_ids = [bm_title_index["doc_ids"][di] for di, _ in bm_top]
            bm_ids = [i for i in bm_ids if i not in pool]
            if bm_ids:
                got = client.get(collection_name, ids=bm_ids,
                                 output_fields=["title", "text"])
                for row_e in got:
                    if row_e["id"] not in pool:
                        pool[row_e["id"]] = {"title": row_e.get("title", ""),
                                             "text": row_e.get("text", "")}
            e_added = len(pool) - n_vec
            items = list(pool.items())
            if items:
                pairs = [(row["question"], ent["title"] + "\n" + ent["text"]) for _, ent in items]
                raw = reranker.predict(pairs)
                scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
                ranked = [ent for (_, ent), _ in
                          sorted(zip(items, scores), key=lambda t: t[1], reverse=True)][:TOP_K]
                e_sr, e_rr = find_gold_ranks([ent["title"] for ent in ranked], golds)
                e_s, e_r = e_sr[0], e_rr[0]
                record(stats_bm25pool, e_s, e_r, ranks=e_sr)

        # idx 列：老题有 "idx"，难题集只有 "idxs" —— 统一取第一个 gold 当行标识（打印/对账用）
        per_row.append({"idx": row["gold_idxs"][0], "lang": row["lang"],
                        "gold_n": len(golds),
                        "a_s": c_strict, "a_r": c_relaxed, "a_all": all_rank(c_sr),
                        "a_rec": recall_at(c_sr, TOP_K),
                        "b_s": r_strict, "b_r": r_relaxed, "b_all": all_rank(r_sr),
                        "b_rec": recall_at(r_sr, TOP_K),
                        "bm_s": bm_s, "bm_r": bm_r,
                        "bm_all": all_rank(bm_sr) if bm_sr else None,
                        "bm_rec": recall_at(bm_sr, TOP_K) if bm_sr else 0.0,
                        "d_s": d_s, "d_r": d_r,
                        "d_all": all_rank(d_sr) if d_sr else None,
                        "d_rec": recall_at(d_sr, TOP_K) if d_sr else 0.0,
                        "e_s": e_s, "e_r": e_r, "e_added": e_added,
                        "e_all": all_rank(e_sr) if e_sr else None,
                        "e_rec": recall_at(e_sr, TOP_K) if e_sr else 0.0})

    # ---------- 第四步：打印逐道题明细 + 四种方式汇总对比 ----------
    def fmt(s, r):
        if not s and not r:
            return "未命中"
        return f"{('@'+str(s)) if s else '-'}/{('@'+str(r)) if r else '-'}"

    def cell(s, r, on):
        return fmt(s, r) if on else "—"      # 没跑那条路就显示 —

    show_c = bm_index is not None
    show_d = reranker is not None
    show_e = bm_title_index is not None and reranker is not None
    print(f"\n{'idx':>6} {'lang':<3} {'A.content':>12} {'B.RRF':>12} {'C.+BM25':>12} {'D.rerank':>12}"
          + (f" {'E.D+补料':>12}" if show_e else ""))
    print("-" * (110 + (13 if show_e else 0)))
    for row in per_row:
        print(f"{row['idx']:>6} {row['lang']:<4} "
              f"{cell(row['a_s'], row['a_r'], True):>12} "
              f"{cell(row['b_s'], row['b_r'], True):>12} "
              f"{cell(row['bm_s'], row['bm_r'], show_c):>12} "
              f"{cell(row['d_s'], row['d_r'], show_d):>12}"
              + (f" {cell(row['e_s'], row['e_r'], show_e):>12}" if show_e else ""))

    # ★ 多 gold 的题才补这张逐题表：单跳到底"拿全了没"（all@8）+ "拿了多少"（recall@8）。
    #   它比上面那张更重要 —— 上面那张只看"第一个 gold"，多跳题的真实成败全在这张里。
    #   旧 25 题是单 gold，这张表不会打印 → 旧输出一个字不变。
    if any(pr["gold_n"] > 1 for pr in per_row):
        def acell(pr, pfx):
            a, rec = pr[pfx + "_all"], pr[pfx + "_rec"]
            return f"{('@' + str(a)) if a else '未拿全'}/{rec:.0%}"
        print(f"\n★ 多跳逐题（'未拿全' = 有 gold 掉出 top-{TOP_K}；分母是这题的全部 gold）")
        print(f"{'idx':>6} {'gold':>4} {'A.content':>16} {'B.RRF':>16} {'D.rerank':>16}"
              + (f" {'E.D+补料':>16}" if show_e else ""))
        print("-" * (70 + (17 if show_e else 0)))
        for pr in per_row:
            print(f"{pr['idx']:>6} {pr['gold_n']:>4} "
                  f"{acell(pr, 'a'):>16} {acell(pr, 'b'):>16} {acell(pr, 'd'):>16}"
                  + (f" {acell(pr, 'e'):>16}" if show_e else ""))

    n = len(rows)
    def show_summary(tag, stats, show=True):
        if not show:
            return
        print(f"\n[{tag}] 共 {n} 条")
        for mode in ("strict", "relaxed"):
            print(f"  [{mode}] " + "  ".join(
                f"hit@{k}={stats[mode][k]}/{n} ({stats[mode][k]/n:.0%})" for k in (1, 3, 5, 8)))
        # ★ D1 加的两个口径。单 gold 时 all@k 必然**逐题**等于 hit@k（数学恒等）——
        #   所以在旧题上这两个数不是新信息，而是"改造没改坏"的对账依据；多 gold 时它们才是主角。
        print(f"  [all]    " + "  ".join(
            f"all@{k}={stats['all'][k]}/{n} ({stats['all'][k]/n:.0%})" for k in (1, 3, 5, 8)))
        print(f"  [recall] " + "  ".join(
            f"recall@{k}={stats['recall'][k]/n:.0%}" for k in (1, 3, 5, 8)))

    show_summary("A. content 单路 (A4基线)", stats_content)
    show_summary("B. content + question RRF (A5 线上)", stats_rrf)
    show_summary("C. content + question + BM25 RRF (B1 不采用)", stats_bm25, show=show_c)
    show_summary("D. 双路召回池 + reranker 精排 (B2)", stats_rerank, show=show_d)
    show_summary(f"E. D + BM25 只补料不投票 (B1复活赛, 每次补 {BM25_POOL} 条)",
                 stats_bm25pool, show=show_e)
    if show_e:
        added = [pr["e_added"] for pr in per_row]
        print(f"  [补料量] 平均净增 {sum(added)/len(added):.1f} 条/题"
              f"（最少 {min(added)}，最多 {max(added)}）—— 全是向量池子里没有的")

    # 对比：C / D / E 相对 B，分三类报（救回 / 挤掉 / 名次变动）
    def crit(pr, pfx):
        """比较两个方案时拿什么当"名次" —— ★ 多 gold 题必须用 all_rank（拿全的名次）。

        只看第一个 gold 会漏掉整整一类变化：**第一个 gold 在前 8、第二个掉出去了**。
        那恰好是难题集存在的理由。E 路第一次跑我就这么漏掉了 idx 41635：
        D 和 E 的第一个 gold 都是 @1，按"只看第一个"判，两次结果长得一模一样，
        而实际上 D 那题根本没拿全（50%）、E 拿全了（100%）。
        单 gold 时 all_rank 恒等于第一个 gold 的名次 → 旧 25 题的输出一个字不变。
        """
        if pr["gold_n"] > 1:
            return pr[pfx + "_all"]
        return pr[pfx + "_s"] if pr[pfx + "_s"] is not None else pr[pfx + "_r"]

    def csay(pr, pfx):
        """跟 crit 配套的显示：多 gold 报"拿全名次/拿了几成"，单 gold 报老样子 @n/@n。"""
        if pr["gold_n"] > 1:
            a, rec = pr[pfx + "_all"], pr[pfx + "_rec"]
            return f"{('@' + str(a)) if a else '未拿全'}/{rec:.0%}"
        return fmt(pr[pfx + "_s"], pr[pfx + "_r"])

    _multi = any(pr["gold_n"] > 1 for pr in per_row)
    _crit_name = "all_rank(拿全)" if _multi else "第一个 gold 的名次"

    def show_vs_b(label, pfx, show=True):
        if not show:
            return
        rescued, dropped, moved = [], [], []
        for row in per_row:
            b_k = crit(row, "b")
            x_k = crit(row, pfx)
            if b_k is None and x_k is not None:
                rescued.append((row["idx"], csay(row, pfx)))
            elif b_k is not None and x_k is None:
                dropped.append(row["idx"])
            elif b_k is not None and x_k is not None and b_k != x_k:
                moved.append((row["idx"], f"{b_k}→{x_k}"))
        print(f"\n[{label}] 相对 B（判据：{_crit_name}）")
        if rescued:
            print(f"  🎯 救回 {len(rescued)} 题进 top-8：")
            for idx, rank in rescued:
                print(f"       idx {idx}  gold {rank}")
        if dropped:
            print(f"  ⚠️  挤掉 {len(dropped)} 题出 top-8：")
            for idx in dropped:
                print(f"       idx {idx}")
        if moved:
            print(f"  ↔ 都还在前8，但名次变了 {len(moved)} 题：")
            for idx, mv in moved:
                print(f"       idx {idx}: {mv}")
        if not rescued and not dropped and not moved:
            print("  名单和名次完全一样")

    show_vs_b("C(B1)", "bm", show=show_c)
    show_vs_b("D(B2)", "d", show=show_d)
    show_vs_b("E(B1复活赛)", "e", show=show_e)
    # ★ D vs E：这一路存在的唯一理由 —— 补料到底"救回了谁 / 挤掉了谁"。
    #   两边都跑了才有意义，所以单独比，不和上面那张 "相对 B" 的表混在一起。
    if show_e:
        e_won, e_lost = [], []
        for pr in per_row:
            d_k, e_k = crit(pr, "d"), crit(pr, "e")
            if d_k == e_k:
                continue
            if e_k is None:                       # D 有、E 没了
                e_lost.append((pr["idx"], "掉出top8", pr["e_added"]))
            elif d_k is None:                     # E 有、D 没有 = 补料真救回
                e_won.append((pr["idx"], csay(pr, "e"), pr["e_added"]))
            elif e_k < d_k:                       # 都在，E 拿全名次更靠前
                e_won.append((pr["idx"], f"{d_k}→{e_k}", pr["e_added"]))
            else:                                 # 都在，E 拿全名次更靠后
                e_lost.append((pr["idx"], f"{d_k}→{e_k}", pr["e_added"]))
        print(f"\n[E vs D] （判据：{_crit_name}）补料救回 {len(e_won)} 题 / 挤掉 {len(e_lost)} 题")
        for idx, rank, add in e_won:
            print(f"  🎯 idx {idx}  {rank}  （这次补进 {add} 条新料）")
        for idx, rank, add in e_lost:
            print(f"  ⚠️  idx {idx}  {rank}  （这次补进 {add} 条新料 —— 是它把好条目挤出去的）")
        if not e_won and not e_lost:
            print("  一次翻盘和一次挤压都没有 —— 补料对这套题毫无影响")

    # ---------- 第五步：逐题明细落盘成 CSV，方便以后翻 ----------
    with io.open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        # ★ 前 12 列**一个字不动** —— 四个诊断脚本（diag_miss / diag_gold_exists /
        #   rerank_peek / bm25.cmd_probe）读的是这个 CSV，并且依赖单列 gold_title。
        #   新口径一律**追加在后面**，老读法不会坏。
        w.writerow(["idx", "lang", "question", "gold_title",
                    "content_strict", "content_relaxed",
                    "rrf_strict", "rrf_relaxed",
                    "rrf_bm25_strict", "rrf_bm25_relaxed",
                    "rerank_strict", "rerank_relaxed",
                    # ---- 以下 D1 新增 ----
                    "gold_n", "gold_titles",
                    "content_all", "rrf_all", "rrf_bm25_all", "rerank_all",
                    "content_recall8", "rrf_recall8", "rerank_recall8",
                    # ---- 以下 B1 复活赛（E 路）新增 ----
                    # ★ bm25_pool 这一列不能省：补料条数是个旋钮，指标**随它变**。
                    #   只存指标不存配置，三个月后翻这张表的人没法判断那批数是在什么
                    #   设置下跑出来的 —— 而"数字脱离了产生它的条件"正是本项目
                    #   反复吃过亏的那类问题。
                    "bm25_pool",
                    "bm25pool_strict", "bm25pool_relaxed", "bm25pool_all",
                    "bm25pool_recall8", "bm25pool_added"])
        for row, pr in zip(rows, per_row):
            w.writerow([row["gold_idxs"][0], row["lang"], row["question"], row["gold_title"],
                        pr["a_s"], pr["a_r"], pr["b_s"], pr["b_r"],
                        pr["bm_s"], pr["bm_r"], pr["d_s"], pr["d_r"],
                        pr["gold_n"],
                        json.dumps(row["gold_titles"], ensure_ascii=False),
                        pr["a_all"], pr["b_all"], pr["bm_all"], pr["d_all"],
                        pr["a_rec"], pr["b_rec"], pr["d_rec"],
                        BM25_POOL,
                        pr["e_s"], pr["e_r"], pr["e_all"], pr["e_rec"], pr["e_added"]])
    print(f"\n明细已存: {OUT_CSV}")


if __name__ == "__main__":
    # 第一个参数是 selftest → 只跑纯逻辑自检（不加载模型、不连 Milvus）
    if len(sys.argv) > 1 and sys.argv[1].strip().lower() == "selftest":
        raise SystemExit(selftest())
    main()
