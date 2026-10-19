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

HERE = Path(__file__).resolve().parent.parent   # 本脚本所在的绝对路径文件夹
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
    # 打开对应文件，取出每一行
    for line in io.open(path or EVAL_SET, encoding="utf-8"):
        # 去除行首行尾的空白字符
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
    # 遍历每一个 gold
    for gold_title in gold_titles:
        # 初始化strict_rank, relaxed_rank
        strict_rank, relaxed_rank = None, None
        # 遍历召回的每一个样本对应的标题
        for j, retrieved_title in enumerate(retrieved_titles):  # 从第 1 名(下标0)往后逐个看
            # 如果 strict_rank 还没找到，且 retrieved_title 和 gold_title 一字不差
            if strict_rank is None and retrieved_title == gold_title:
                # 记录和 gold 完全一致的名次
                strict_rank = j + 1
            if relaxed_rank is None and (
                    retrieved_title == gold_title  # 一字不差
                    or text_similarity(retrieved_title, gold_title) >= RELAX_SIM  # 高度相似
                    or (gold_title and (gold_title in retrieved_title or retrieved_title in gold_title))):
                # 记录和 gold 高度相似的名次
                relaxed_rank = j + 1  # 一个包含另一个也算
            # 如果两个名次都找到了，就换下一个 gold
            if strict_rank is not None and relaxed_rank is not None:
                break  # 这一个 gold 找齐了，换下一个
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
    global EVAL_SET, OUT_CSV, BM25_POOL
    # ---------- 第零步：选评测集（D1 加的；缺省 = 旧 25 题，行为不变）----------
    # sys.argv[1:] 里可以放评测集编号（数字），也可以放评测集文件（路径）。
    argv = sys.argv[1:]
    # print(argv.append(1))
    # --bm25-pool N：E 路补料条数（不写 = 0 = 不跑 E 路，输出跟以前一模一样）
    # 如果有 --bm25-pool，则把 --bm25-pool 及其参数移出 argv
    if "--bm25-pool" in argv:
        # 找到 --bm25-pool 的下标
        j = argv.index("--bm25-pool")
        # 获取 --bm25-pool 后的参数
        BM25_POOL = int(argv[j + 1])
        #
        argv = argv[:j] + argv[j + 2:]
    tag = argv[0].strip().lower() if argv else ""
    if tag not in EVAL_SETS:
        print(f"未知评测集 {tag!r}。可选：" +
              "、".join(f"{k or '(留空)'} → {v[0]}" for k, v in EVAL_SETS.items()))
        raise SystemExit(2)
    set_name, csv_name = EVAL_SETS[tag]
    EVAL_SET = HERE / set_name
    OUT_CSV = HERE / csv_name
    if not EVAL_SET.exists():
        print(f"找不到评测集 {EVAL_SET.name} —— 难题集还没造？见 记忆与Agent_路线图.md 的 D1")
        raise SystemExit(2)

    # ---------- 第一步：读评测题 + 读原始语料，给每道题锚定 gold ----------
    rows = load_eval_set(EVAL_SET)
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    for row in rows:
        row["gold_idxs"] = gold_idxs(row)  # 两种格式 → 一律 list
        row["gold_titles"] = load_gold_titles(row["gold_idxs"], kb)
        row["gold_title"] = row["gold_titles"][0]  # 单列保留，向后兼容（诊断脚本读它）
    # 有多少句 gold
    n_gold = sum(len(r["gold_titles"]) for r in rows)
    print(f"评测集 {set_name}：{len(rows)} 条题 / {n_gold} 个 gold"
          f"（{'单跳' if n_gold == len(rows) else '**含多跳**'}）")

    # ---------- 第二步：加载 embedding 模型 + 连 milvus（复用你生产用的 OREantest） ----------
    from ingest.OREantest import (init_milvus_lite, load_embedding, get_batch_embedding,
                           COLLECTION_NAME, rrf_fuse_lists)
    my_embedding = load_embedding()  # bge 向量模型（只加载它，不加载 qwen 生成模型）
    client = init_milvus_lite()  # 连本地 milvus_lite.db（连哪个集合由 BUILD_TAG 决定）
    collection_name = COLLECTION_NAME  # 尺子量哪个库，跟着 BUILD_TAG 走

    # ---------- 第二步半：可选加载 BM25 索引 + reranker（各自的路才需要，缺失就跳过） ----------
    # bm25：C 路（B1，实测不采用，仍保留看变化）；reranker：D 路（B2，当前主角）

    bm_index = None
    from core import bm25 as bm25_mod
    bm_path = bm25_mod.index_path(collection_name)


















if __name__ == "__main__":
    set_name, csv_name = EVAL_SETS['hard']
    rows = load_eval_set(EVAL_SETS['hard'][0])
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    for row in rows:
        row["gold_idxs"] = gold_idxs(row)  # 两种格式 → 一律 list
        row["gold_titles"] = load_gold_titles(row["gold_idxs"], kb)
        row["gold_title"] = row["gold_titles"][0]  # 单列保留，向后兼容（诊断脚本读它）
        print(row)
    n_gold = sum(len(r["gold_titles"]) for r in rows)
    print(f"评测集 {set_name}：{len(rows)} 条题 / {n_gold} 个 gold"
          f"（{'单跳' if n_gold == len(rows) else '**含多跳**'}）")
    # print(f"评测集：{len(rows)} 条题")
    # for row in rows:
    #     row = gold_idxs(row)
    #     print(row)
    # s = load_gold_title(30474, KB_JSON)
    # print(s)
    # main()
