# -*- coding: utf-8 -*-
"""
D1 挖掘工具 —— 从语料里挖"难题集"的候选素材，产出给人读的 hard_candidates.md。

为什么要它
----------
难题集不能凭空写。凭空写出来的题，很可能 gold 本来就能单跳召回 —— 那不叫"难"，
叫"没测出东西"。所以倒过来做：**先从检索系统真实会召回到的东西里挖，再人工核对成题**。
挖出来的关联就是检索真实会搞混的东西，造的题天然贴着真实失败模式。

两条通道（互不依赖，可分开跑）
----------------------------
① multihop 素材（要 Milvus → **跑之前关掉网页**，单进程独占锁）
   抽样若干 QA，拿它自己的标题当查询跑**线上那条路**（OREantest.rerank_search）。
   第 1 名基本就是它自己，所以 **第 2~6 名 = 语义相关、但不是答案的邻居** ——
   这些邻居正是"需要两份资料合起来才能答"的天然素材。

② contrast 素材（不要 Milvus）
   在**5 万条标题**上另建一份 BM25 倒排索引，召回后用 text_similarity 精判高相似对。
   ★ 建在**标题**上，不是正文 —— B1（BM25 建在正文上）失败的根因就在这：
     正文里"海洋""中国"这类词满地都是，查询一进去先撞上一堆高频词，
     真正区分两条问答的**问题本身**反而没被用上。

用法
----
    ../venv/Scripts/python.exe probe_hard.py          # 两条通道都跑（先关网页！）
    ../venv/Scripts/python.exe probe_hard.py titles   # 只跑 ②（不碰 Milvus，网页不用关）
    ../venv/Scripts/python.exe probe_hard.py multihop # 只跑 ①（省掉 ② 那三分钟）
    ../venv/Scripts/python.exe probe_hard.py render   # 不挖，只拿缓存重出 md（改排版用）
    ../venv/Scripts/python.exe probe_hard.py show 166 20937   # 打某几条 idx 的问答全文

产物（全在 F 盘本目录，绝不写 C 盘）
    hard_candidates.md           ★ 给人读的候选清单 —— 唯一需要你看的东西
    data/probe_hard_raw.json     原始挖掘结果（缓存：重出 md 不用重挖）
    data/probe_title_index.pkl   标题倒排索引（缓存：5 万条 jieba 分词要一分多钟）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线：绝不联网 HuggingFace
import io
import json
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))      # 保证从任何目录启动都能 import 本目录的模块
DATA = HERE / "data"
KB_JSON = DATA / "OceanInstruct-v0.2.json"
RAW_JSON = DATA / "probe_hard_raw.json"
TITLE_IDX_PKL = DATA / "probe_title_index.pkl"
OUT_MD = HERE / "eval" / "hard_candidates.md"
RERANK_CACHE = HERE / "huggingface_cache"

# ============ 可调旋钮（改完记得看 print 出来的口径回显）============
N_SAMPLE = 300        # 抽样多少条 QA 去跑多跳通道（300 条 ≈ 十分钟，看显卡）
SEED = 20260918       # 固定随机种子：同样的输入必须挖出同样的结果，否则没法复现、没法对账
NEIGH_LO, NEIGH_HI = 2, 6     # 邻居取第 2~6 名（第 1 名是它自己，不算）
RETRIEVE_K = 8        # 检索深度，必须比 NEIGH_HI 深
TITLE_TOPK = 20       # 标题 BM25 每条粗召回几个近邻，再拿去精判
DF_CAP = 3000         # df 超过它的词不拿来"捞候选"（≈停用词，idf≈0，捞出来也没分）—— 见 title_search
CONTRAST_SIM = 0.55      # 兄弟题：精判相似度**下限**（低于这个不像"兄弟"，是两回事）
CONTRAST_SIM_HI = 0.95   # ★ 兄弟题：相似度**上限**（高于它 = 同一个问题换了个说法，不是兄弟）
SIM_BIN = 0.05           # 相似度分布直方图的格子宽度
CONTRAST_KEEP = 300      # 兄弟题最多存多少对进缓存（按相似度从高往低截）
CONTRAST_KEEP_HI = 60    # 近似重复题最多存多少对（只作参考，不用存太多）
RENDER_TOP = 40       # md 里多跳通道最多"全量展开"多少条候选
RENDER_SCAN = 60      # 兄弟题：先扫这张紧凑表挑（差异一栏是判断的全部依据）
RENDER_DETAIL = 12    # 兄弟题：再展开这么多条细看答案

# 复用 eval_retrieval 的两样东西，**故意不抄一份**（两份实现必然漂移）：
#   text_similarity —— 同一把相似度尺子，挖掘和评测口径必须一致
#   RELAX_SIM       —— 同一个"算同一条题"的阈值
# eval_retrieval 模块级只有 stdlib import，import 它不会顺带加载任何模型。
from eval import eval_retrieval as er
from eval.eval_retrieval import text_similarity, RELAX_SIM


# ============================================================
# 语料读取
# ============================================================
def load_kb():
    """把语料读成三份：标题表 / 答案表 / 标题→idx 反查表。

    ★ 为什么要有 title2idxs：检索返回的 chunk 只带 title 文本，不带"它来自语料第几行"。
      而难题集的 gold 必须锚定 idx。所以拿 title 反查 —— 这是唯一能把检索结果接回语料的桥。
    ⚠️ 50,228 行里只有 50,113 个不同标题 —— 有 **79 个标题重复**（最多一组 6 份答案），
      一共多出 115 行。所以反查结果是**列表**，不是单个 idx。
      重复标题的问答在 pick_samples 里会被整个排除掉（见那里的注释）。
    """
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    titles = [r["conversations"][0]["value"].strip() for r in kb]
    answers = [r["conversations"][1]["value"] for r in kb]
    title2idxs = {}
    for i, t in enumerate(titles):
        title2idxs.setdefault(t, []).append(i)
    return titles, answers, title2idxs


def pick_samples(titles, answers, n, seed):
    """挑 n 条"值得挖"的 QA，返回它们的 idx。

    筛掉的四类（每一条都有理由，不是随手写的）：
      - 标题 <10 字：太泛（"什么是海浪"），邻居会是随便一堆，挖出来的"关联"没有意义
      - 标题 >80 字：常是"背景铺垫 + 问题"的长文，检索时背景词占满分数，邻居信号被淹
      - 答案 <80 字：本身就没内容，跟它配对的邻居更没内容，凑不出需要"合起来看"的题
      - **79 个重复标题**：同一个问题有 2~6 份答案，挖出来的"邻居"其实是它自己的兄弟
        —— 那不是"需要两份资料"，那是"一份资料存了六遍"，会造出假的多跳题
    """
    cnt = Counter(titles)
    pool = [i for i, t in enumerate(titles)
            if 10 <= len(t) <= 80 and len(answers[i]) >= 80 and cnt[t] == 1]
    random.Random(seed).shuffle(pool)
    print(f"    可挖的 QA 共 {len(pool)} 条，从中抽 {n} 条")
    return sorted(pool[:n])


# ============================================================
# 通道 ② 的地基：标题倒排索引
# ============================================================
def build_title_index(titles):
    """在"标题"上建 BM25 倒排索引。结构照 bm25.build_full_index，只把语料换成标题。

    倒排表 postings： 词 -> [(doc_i, 该篇出现次数), ...]
    ★ 它的全部意义在于：查询时**不用每条都过一遍**。
      5 万条标题互相比 = 25 亿次打分，跑不动；顺着查询词的倒排表走，只碰真正命中的那几篇。
    """
    from core import bm25 as bm25_mod
    t0 = time.time()
    postings, doc_len = {}, []
    total = 0
    for i, t in enumerate(titles):
        toks = bm25_mod.tokenize(t)
        doc_len.append(len(toks))
        total += len(toks)
        for term, f in Counter(toks).items():
            postings.setdefault(term, []).append((i, f))
        if (i + 1) % 10000 == 0:
            print(f"    已切词 {i + 1}/{len(titles)} … {time.time() - t0:.0f}s", flush=True)
    N = len(titles)
    print(f"    标题索引建好：{N} 篇 / {len(postings)} 个词 / 平均 {total / N:.1f} 词每篇"
          f" / 耗时 {time.time() - t0:.0f}s")
    return {
        "postings": postings, "doc_len": doc_len, "N": N,
        "avgdl": total / N, "k1": 1.2, "b": 0.75,
        # ★ 故意跨模块复用 bm25.py 的 _idf，而不是抄一份公式 ——
        #   抄了就有两份 IDF，将来改一处忘一处，分数会**悄悄**变（最难查的那种 bug）。
        "idf": {w: bm25_mod._idf(N, len(l)) for w, l in postings.items()},
    }


def load_title_index(titles):
    """有缓存就用缓存（切 5 万条标题要一分多钟，别每次重算）。"""
    if TITLE_IDX_PKL.exists():
        with open(TITLE_IDX_PKL, "rb") as f:
            idx = pickle.load(f)
        if idx.get("N") == len(titles):
            print(f"    已载入标题索引缓存：{TITLE_IDX_PKL.name}（{idx['N']} 篇）")
            return idx
        print(f"    标题索引缓存对不上（缓存 {idx.get('N')} 篇 / 现在 {len(titles)} 篇）→ 重建")
    print("    建标题索引（第一次要一分多钟，之后走缓存）…")
    idx = build_title_index(titles)
    with open(TITLE_IDX_PKL, "wb") as f:
        pickle.dump(idx, f)
    print(f"    已存 {TITLE_IDX_PKL.name}")
    return idx


def title_search(idx, query_tokens, top_k=TITLE_TOPK):
    """在标题倒排表上打分，返回前 top_k 的 [(doc_i, 分), ...]。

    和 bm25.full_search 是同一套公式，只多了一个 **DF_CAP 剪枝**：
    "的""是""什么"这类词 df 上万，idf≈0 —— 它们既不给分，又会把候选集合撑到全库
    （5 万条查询 × 每条捞 5 万候选 = 跑不动）。所以 df > DF_CAP 的词**不拿来捞候选**。
    ⚠️ 只在"捞候选"这一步剪，**不打分不参与剪** —— 分数口径没变，只是漏掉一些本来也是 0 分的边。
    """
    k1, b, avgdl, dl = idx["k1"], idx["b"], idx["avgdl"], idx["doc_len"]
    scores = {}
    for term in query_tokens:
        posting = idx["postings"].get(term, ())
        if len(posting) > DF_CAP:
            continue
        idf = idx["idf"][term]
        for doc_i, f in posting:
            denom = f + k1 * (1 - b + b * dl[doc_i] / avgdl)
            scores[doc_i] = scores.get(doc_i, 0.0) + idf * (f * (k1 + 1)) / denom
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_k]


def bigram_jaccard(a: str, b: str) -> float:
    """字符二元组的 Jaccard 相似度 —— 一把**很便宜的粗尺子**，只为筛掉明显不像的。

    为什么要有它：difflib 的 ratio() 是纯 Python 的字符级比对，60 字的标题一次约 1.5ms。
    几十万对就是十几分钟。先用这个 O(n) 的粗筛把候选砍掉九成，再上贵的细尺子。
    ★ 这就是"二段式"的通用套路：**便宜的先筛，贵的后判** —— 标题 BM25 粗召回 → 本函数 → difflib。
    """
    if not a or not b:
        return 0.0
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


# ============================================================
# 通道 ①：多跳素材（要 Milvus）
# ============================================================
def mine_multihop(sample_idxs, titles, answers, title2idxs,
                  client, collection_name, reranker, my_embedding):
    """对每个抽中的 QA，用**它自己的标题**跑线上检索，收第 2~6 名当"邻居"。

    为什么用检索系统当挖掘器，而不是拿向量库硬算最近邻：
      检索系统挖出来的关联，**就是检索真实会召回到的东西** —— 造的题天然贴着真实失败模式。
      拿 embedding 硬算最近邻，挖出来的可能是"向量像但人根本不会混"的对，白挖。
    """
    from ingest.OREantest import get_batch_embedding, rerank_search
    qs = [titles[i] for i in sample_idxs]
    print(f"    先把 {len(qs)} 条种子标题一次全转向量…")
    embs = get_batch_embedding(qs, my_embedding)      # 一次转完，别一条一条转

    out, t0 = [], time.time()
    for k, (i, q, emb) in enumerate(zip(sample_idxs, qs, embs)):
        try:
            hits = rerank_search(client, collection_name, emb, q,
                                 top_k=RETRIEVE_K, reranker=reranker)
        except Exception as e:
            # 单条失败不该毁掉整轮挖掘（挖 300 条要十分钟，第 290 条崩了重来很亏）
            print(f"    [跳过] idx {i} 检索失败：{type(e).__name__}: {e}")
            continue
        neigh, seen = [], {q}
        for rank, h in enumerate(hits, 1):
            if not (NEIGH_LO <= rank <= NEIGH_HI):
                continue
            ht = h.get("title", "")
            if not ht or ht in seen:
                continue
            # 标题跟种子几乎一样 = 同一条问答的另一个 chunk（或 79 个重题之一）
            # → 它不是"另一份资料"，是同一份资料的另一块，不能当多跳素材
            if text_similarity(ht, q) >= RELAX_SIM or ht in q or q in ht:
                continue
            seen.add(ht)
            neigh.append({"rank": rank, "score": round(float(h["score"]), 4), "title": ht,
                          "idx": (title2idxs.get(ht) or [None])[0]})
        if neigh:
            out.append({"seed_idx": i, "seed_title": q, "neighbors": neigh,
                        "best": max(n["score"] for n in neigh)})
        if (k + 1) % 25 == 0:
            print(f"    已挖 {k + 1}/{len(sample_idxs)} … {time.time() - t0:.0f}s", flush=True)

    # 按"最相关的那个邻居有多相关"从高往低排：邻居分越高 = 检索越容易搞混 = 越值得造题
    out.sort(key=lambda d: d["best"], reverse=True)
    print(f"    多跳候选 {len(out)} 条（有邻居的种子数）/ 种子 {len(sample_idxs)} 条")
    return out


# ============================================================
# 通道 ②：兄弟题素材（不要 Milvus）
# ============================================================
def mine_contrast(idx, titles, answers):
    """找"兄弟题"：标题高度相似、但答案不同的成对问答（如 非破碎波 vs 破碎波）。

    三段式，一级比一级贵：
      1. 标题 BM25 粗召回（倒排表，快）        → 每条标题取 20 个近邻
      2. bigram_jaccard 粗筛（O(n)，很便宜）   → 砍掉明显不像的
      3. difflib text_similarity 精判（贵）    → 留下真正高度相似的
    ★ 为什么必须分级：5 万条标题两两比 = 12.6 亿对，**任何一级单独用都跑不动**。
    """
    from core import bm25 as bm25_mod
    t0 = time.time()
    cand = set()                      # 用 a*N+b 编码成单个整数，比存 (a,b) 元组省一半内存
    N = len(titles)
    for i, t in enumerate(titles):
        for j, _ in title_search(idx, bm25_mod.tokenize(t)):
            if j != i:
                a, b = (i, j) if i < j else (j, i)
                cand.add(a * N + b)
        if (i + 1) % 10000 == 0:
            print(f"    已粗召回 {i + 1}/{N} … {time.time() - t0:.0f}s", flush=True)
    print(f"    粗召回 {len(cand)} 对 → bigram 粗筛 → difflib 精判…")

    ok, hi, hist = [], [], Counter()      # ok = 真兄弟题 / hi = 近似重复题 / hist = 全量分布
    n_pass, n_exact = 0, 0
    for code in cand:
        a, b = divmod(code, N)
        # ① 标题字符串完全相同 = 同一个问题被收录了多份（那 79 个重复标题）。
        #    不是"兄弟题"，是**同一份资料**：题面一样，出不了"A 和 B 有何区别"。
        #    而且它相似度恒为 1.000，排序后会霸占榜首把真兄弟全挤下去，必须滤掉。
        if titles[a] == titles[b]:
            n_exact += 1
            continue
        if bigram_jaccard(titles[a], titles[b]) < 0.5:
            continue                  # 粗尺子就不过，别浪费贵尺子
        n_pass += 1
        sim = text_similarity(titles[a], titles[b])
        if sim < CONTRAST_SIM:
            continue
        # 直方图统计**全量**（在截断之前），它就是用来回答"到底哪个区间才是真兄弟"的
        hist[round(min(int(sim / SIM_BIN) * SIM_BIN, 1.0 - SIM_BIN), 2)] += 1
        rec = {"idx_a": a, "idx_b": b, "sim": round(sim, 4)}
        # ② ★ 上界：sim 高到 0.95 以上，是"同一个问题换了个说法"（差一个"的"、差一个连字符、
        #    单复数）。题面根本是同一道 —— 出不了对比题。但它们**不是垃圾**：
        #    两条答案常常互补，合起来才完整，那正是 multihop 的另一种来源（见 render 第三节）。
        (hi if sim >= CONTRAST_SIM_HI else ok).append(rec)
    ok.sort(key=lambda d: d["sim"], reverse=True)
    hi.sort(key=lambda d: d["sim"], reverse=True)
    print(f"    滤掉重复标题 {n_exact} 对 → 粗筛过了 {n_pass} 对 → "
          f"真兄弟 {len(ok)} 对（sim {CONTRAST_SIM}~{CONTRAST_SIM_HI}）/ "
          f"近似重复 {len(hi)} 对（sim >= {CONTRAST_SIM_HI}）/ 耗时 {time.time() - t0:.0f}s")
    return {"ok": ok[:CONTRAST_KEEP], "hi": hi[:CONTRAST_KEEP_HI],
            "n_exact": n_exact, "n_pass": n_pass, "n_cand": len(cand),
            "n_ok_total": len(ok), "n_hi_total": len(hi),
            "hist": {str(k): v for k, v in sorted(hist.items())}}


# ============================================================
# 出稿：给人读的 hard_candidates.md
# ============================================================
def clip(s, n):
    """截断成一行能看的预览（换行会撑破 markdown 的引用块）。"""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " …"


def has_number(s):
    """粗判"这段里有没有数值" —— 用来标记可能适合出 compute（数值串联）题的素材。"""
    return any(c.isdigit() for c in s)


def diff_hint(a, b):
    """★ 把两条标题的**差异片段**挑出来 —— 这一列才是人眼判断兄弟题的全部依据。

    为什么必须有它：相似度是个**数字**，而它恰恰分不清这两种情况
        「arsenic ↔ antibiotic」  内容词不同 → 真兄弟，能出"A 和 B 有什么区别"
        「measure ↔ monitor」    虚词互换 → 换个说法，题面根本是同一道
    两者的 sim 都是 0.948~0.950 —— **靠数字分不出来**，但差异摆出来人一眼就分得清。

    ★ 实现只做"掐头去尾"（最长公共前缀 + 最长公共后缀），**不用 difflib 的 get_opcodes**：
      试过 difflib，中文对很干净（差异正好是单个汉字），但英文会烂 ——
      它为了找最长匹配块，会把 "measure"/"monitor" 切成 m|eas|ure 三段，
      再把替换片段首尾相接就拼成乱码（"easue" ‖ "onito"）。
      掐头去尾永远给出**连续可读**的片段，中英文都不会烂。
      代价：两处分开的差异会被合并成一个跨度 —— 但那个跨度本身也是有用的信息。

    这正是"标尺量不出来的那部分必须人工看"（39389 的教训）。
    我们能做的是**把信息摆到人眼前**，不是替他判。
    """
    n = min(len(a), len(b))
    p = 0
    while p < n and a[p] == b[p]:          # 公共前缀
        p += 1
    s = 0
    while s < n - p and a[-1 - s] == b[-1 - s]:   # 公共后缀（不许越过前缀）
        s += 1
    return a[p:len(a) - s].strip(), b[p:len(b) - s].strip()


def cell_text(s, n):
    """表格单元格用：clip 之后还要转义竖线，否则标题里的 | 会把整张表撑破。"""
    return clip(s, n).replace("|", "\\|")


def overlap_coef(ta: set, tb: set) -> float:
    """★ 重叠系数 = |A∩B| / min(|A|,|B|)：**短的那条答案，有多少比例的词也出现在长的那条里**。

    为什么不用 Jaccard：Jaccard 是 |A∩B|/|A∪B|，**惩罚长度差** —— 两条答案说的是同一件事、
    但一条写得长，分母被撑大，分数就偏低（最后那对「氮磷营养盐」就是这么被误判的）。

    实测（拿人工确认过的对子量的，见 D1 的实验记录）：
        确认是同一道题：Jaccard 0.45~0.52  →  重叠系数 0.63~0.83
        确认是真互补　：Jaccard 0.08~0.11  →  重叠系数 0.15~0.23
    重叠系数把两类拉得更开，而且**读得懂**："0.83 = 短答案八成的话长答案里也有"。
    """
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def render(raw, titles, answers):
    mh = raw.get("multihop") or []
    ct = raw.get("contrast") or {}
    if isinstance(ct, list):        # 兼容上一版缓存（那时 contrast 直接就是个 list）
        ct = {"ok": ct, "hi": [], "n_exact": 0, "hist": {}}
    ok, hi = ct.get("ok", []), ct.get("hi", [])
    L = []
    A = L.append
    A("# 难题集候选清单（D1 挖掘产物 · 给人读）")
    A("")
    A(f"> 种子 {SEED} · 多跳抽样 {N_SAMPLE} 条 · 邻居取第 {NEIGH_LO}~{NEIGH_HI} 名 · "
      f"兄弟题 sim 落在 {CONTRAST_SIM}~{CONTRAST_SIM_HI}")
    A("")
    A("**这不是评测集。** 这是原料 —— 要你逐条读、逐条判断，挑出能出题的，再改写成题。")
    A("判定只有一条：**这道题是不是真的必须两份资料合起来才能答全？** 不是就别要。")
    A("这一步不能自动化 —— 39389 那道题当初锚错 gold（gold 根本答不了它自己的问题），")
    A("就是因为跳过了人工读答案这一步。")
    A("")
    A("读全文用：`python probe_hard.py show 166 20937`（idx 直接填，可以一次给多个）")
    A("")
    A("---")
    A("")

    # ---------- 通道 ① ----------
    # ★ 排序信号是**答案重合度**（重叠系数），不是检索分也不是标题相似度。
    #   检索分几乎全是 0.99（饱和了，分不出东西）；标题相似度**抓不住"同一道题换个问法"**
    #   （实测那 4 对确认重复的，标题相似度只有 0.27~0.57）。
    #   只有"两条答案说的是不是同一件事"能真正分开 —— 这就是重叠系数。
    from core import bm25 as bm25_mod
    _tok = {}

    def toks(i):
        if i not in _tok:
            _tok[i] = set(bm25_mod.tokenize(answers[i]))
        return _tok[i]

    for d in mh:
        d["ov"] = [overlap_coef(toks(d["seed_idx"]), toks(n["idx"]))
                   if n["idx"] is not None else 1.0     # 反查不到 → 当最重复，排后面
                   for n in d["neighbors"]]
    mh.sort(key=lambda d: min(d["ov"]))       # 答案最不重复的排最前

    A(f"## 一、多跳候选（{len(mh)} 条，按**答案重合度从低往高**排）")
    A("")
    A(f"每条 = 一个**种子问答** + 它的第 {NEIGH_LO}~{NEIGH_HI} 名邻居。")
    A("**如果一个问题必须同时看种子和某个邻居才答得全，它就是一道合格的多跳题** ——")
    A("而现在的检索只会挑一个回来，另一份进不了 top-8。")
    A("")
    A("`答案重合` 是判断的核心：**短答案有多少比例的词也出现在长答案里**。")
    A("")
    A("- **低（< 0.25）** → 两条答案说的是**不同的事** → 有戏，可能是真互补")
    A("- **高（> 0.6）** → 两条答案说的是**同一件事** → 合起来什么也得不到，跳过")
    A("- **中（0.25~0.6）** → 要你读一眼判断（例：0.44 那对「阻渗层 / 洋中脊」其实不相关，是检索错配）")
    A("")
    A("⚠️ 重合低**不等于**就是好素材：也可能只是**两件不相关的事**被检索硬凑在一起")
    A("（例：黄海潮流 ↔ 黄海绿潮）。**所以标题一定要自己读一遍。**")
    A("")
    if not mh:
        A("（空 —— 多跳通道还没跑过：`python probe_hard.py multihop`）")
    for k, d in enumerate(mh[:RENDER_TOP], 1):
        si = d["seed_idx"]
        seedn = " `[含数值]`" if has_number(answers[si]) else ""
        A(f"### M{k:02d} · 种子 idx {si} · 答案重合 {'/'.join(f'{o:.2f}' for o in d['ov'])}"
          f" · 检索分 {d['best']}{seedn}")
        A("")
        A(f"**种子问**：{clip(d['seed_title'], 200)}")
        A(f"**种子答**：{clip(answers[si], 260)}")
        A("")
        for n, ov in sorted(zip(d["neighbors"], d["ov"]), key=lambda t: t[1]):
            ni = n["idx"]
            tag = f"idx {ni}" if ni is not None else "**idx 反查不到**（标题在语料里查无此行）"
            num = " `[含数值]`" if ni is not None and has_number(answers[ni]) else ""
            A(f"- **第{n['rank']}名 · 检索分 {n['score']} · 答案重合 {ov:.2f} · {tag}**{num}")
            A(f"  - 邻问：{clip(n['title'], 200)}")
            if ni is not None:
                A(f"  - 邻答：{clip(answers[ni], 200)}")
        A("")
    if len(mh) > RENDER_TOP:
        A(f"*（另有 {len(mh) - RENDER_TOP} 条没展开，按上面同一格式序在 "
          f"`data/probe_hard_raw.json` 里）*")
        A("")

    # ---------- 通道 ②：真兄弟题 ----------
    A("---")
    A("")
    A(f"## 二、兄弟题候选（展开 {len(ok)} 对 / 共 {ct.get('n_ok_total', 0)} 对，按相似度从高往低）")
    A("")
    A("\"兄弟题\" = 两条问答**问的是同一件事、答案却不一样**"
      "（典型：破碎波 vs 非破碎波，冬季东海 vs 夏季东海）。")
    A("出 `contrast` 题就靠它：题目问\"A 和 B 有什么区别\"，而检索会把 A 的资料拿去答 B。")
    A("")
    if ct.get("hist"):
        A("**相似度分布**（全量统计，不是只有下面展开的这几十对）—— 用它看\"哪个区间才算真兄弟\"：")
        A("")
        A("| 相似度区间 | 对数 | |")
        A("|---|---:|---|")
        mx = max(ct["hist"].values()) or 1
        for kk, vv in sorted(ct["hist"].items(), key=lambda kv: -float(kv[0])):
            bar = "#" * max(1, round(36 * vv / mx))
            mark = " ← 真兄弟在这" if CONTRAST_SIM <= float(kk) < CONTRAST_SIM_HI else ""
            A(f"| {kk} ~ {float(kk) + SIM_BIN:.2f} | {vv} | `{bar}`{mark} |")
        A("")
        A(f"★ 分界线画在 **{CONTRAST_SIM_HI}**：再往上一格就是\"同一个问题换了个说法\"，")
        A("题面根本是同一道，出不了对比题 —— 它们被挪去第三节了（但不是垃圾，见那里）。")
        A("")
    if not ok:
        A("（空 —— 兄弟题通道还没跑过：`python probe_hard.py titles`）")

    # 按"标题对"去重：同一对标题常对应好几组不同 idx（还是那 79 个重复标题搞的鬼）。
    # 不去重的话前 60 行有一大半是同一对在刷屏，白白浪费你的注意力。
    seen_pairs, scan = set(), []
    for d in ok:
        key = (titles[d["idx_a"]], titles[d["idx_b"]])
        if key not in seen_pairs:
            seen_pairs.add(key)
            scan.append(d)
            if len(scan) >= RENDER_SCAN:
                break

    # ---- 第一层：紧凑扫描表。挑题就在这一步，看的是"差异"那一列 ----
    if scan:
        A(f"### 先扫这张表挑（{len(scan)} 对，已按标题对去重）")
        A("")
        A("`差异` 那一列是判断的全部依据 —— 相似度数字**分不出**下面这两种，但差异一眼就能分：")
        A("")
        A("- 差异是**内容词**（`砷`‖`抗生素`、`seagrass`‖`mangrove`、`破碎`‖`非破碎`）"
          "→ **真兄弟**，能出对比题")
        A("- 差异是**虚词/词形**（`measure`‖`monitor`、`dynamics`‖`空`、`的`‖`空`）"
          "→ 换个说法，**跳过**")
        A("")
        A("| # | sim | A 多出来的 ‖ B 多出来的 | A 问 | B 问 |")
        A("|---|---:|---|---|---|")
        for k, d in enumerate(scan, 1):
            ia, ib = d["idx_a"], d["idx_b"]
            da, db = diff_hint(titles[ia], titles[ib])
            A(f"| {k} | {d['sim']} | `{cell_text(da, 26)}` ‖ `{cell_text(db, 26)}` "
              f"| {cell_text(titles[ia], 46)} | {cell_text(titles[ib], 46)} |")
        A("")

    # ---- 第二层：展开前几条，连答案一起看（判断"答案是否真的不同"）----
    if scan:
        A(f"### 再展开前 {min(RENDER_DETAIL, len(scan))} 对细看答案（编号与上表一致）")
        A("")
    for k, d in enumerate(scan[:RENDER_DETAIL], 1):
        ia, ib = d["idx_a"], d["idx_b"]
        da, db = diff_hint(titles[ia], titles[ib])
        A(f"### C{k:02d} · sim {d['sim']} · idx {ia} ↔ idx {ib}")
        A("")
        A(f"**差异**：`{da}` ‖ `{db}`")
        A("")
        A(f"- **A（idx {ia}）问**：{clip(titles[ia], 200)}")
        A(f"  - A 答：{clip(answers[ia], 200)}")
        A(f"- **B（idx {ib}）问**：{clip(titles[ib], 200)}")
        A(f"  - B 答：{clip(answers[ib], 200)}")
        A("")
    if ct.get("n_ok_total", 0) > len(scan):
        A(f"*（全量 {ct['n_ok_total']} 对，本表只列去重后的前 {len(scan)} 对；"
          f"其余全在 `data/probe_hard_raw.json` 里）*")
        A("")

    # ---------- 通道 ② 的另一半：近似重复题 ----------
    A("---")
    A("")
    A(f"## 三、近似重复题（展开 {len(hi)} 对 / 共 {ct.get('n_hi_total', 0)} 对）")
    A("")
    A("这些是**同一个问题换了个说法** —— 差一个\"的\"、差一个连字符、单复数、英式美式拼写。")
    A("**出不了 contrast 题**（题面就是同一道，问不出\"有什么区别\"）。")
    A("")
    A("但它们不是垃圾，反而可能比通道①更好用：")
    A("")
    A("> **两条答案常常是互补的**（一条讲\"渔业资源评估\"，另一条讲\"渔场预测\"），")
    A("> 合起来才完整 —— 那正是 **multihop** 要的素材。")
    A("> 而且它比通道①干净：通道①要靠\"检索会不会搞混\"，这个是语料本身的重复收录，")
    A("> **不依赖任何模型**，所以挖出来的每一对都必然成立。")
    A("")
    A(f"另有 **{ct.get('n_exact', 0)} 对标题字符串完全相同**（一个字都不差）—— 那连"
      "\"换说法\"都不是，是同一份问答被收录了多遍（语料里 79 个标题重复、多出 115 行），已直接滤掉。")
    A("")
    for k, d in enumerate(hi[:12], 1):
        ia, ib = d["idx_a"], d["idx_b"]
        da, db = diff_hint(titles[ia], titles[ib])
        A(f"### R{k:02d} · sim {d['sim']} · idx {ia} ↔ idx {ib}")
        A("")
        A(f"**差异**：`{da}` ‖ `{db}`   ← 就差这么点，所以出不了对比题")
        A(f"- **A（idx {ia}）问**：{clip(titles[ia], 200)}")
        A(f"  - A 答：{clip(answers[ia], 160)}")
        A(f"- **B（idx {ib}）问**：{clip(titles[ib], 200)}")
        A(f"  - B 答：{clip(answers[ib], 160)}")
        A("")

    # ---------- 收尾 ----------
    A("---")
    A("")
    A("## 四、下一步怎么用这份清单")
    A("")
    A("1. **挑**：第一节挑多跳素材、第二节能扫描表按 `差异` 列挑真兄弟、第三节挑近似重复题")
    A("2. **验**：`python probe_hard.py show 5704 5906` 读**两条答案全文**，确认\"答案真的不一样\"")
    A("   （这一步不能自动化 —— 39389 锚错 gold 就是跳过了它）")
    A("3. **写**：改写成题，进 `eval_set_hard.jsonl`，**`note` 字段必填**（写清凭什么这题要多份资料）")
    A("4. **量**：跑 `python eval_retrieval.py hard`，`all@1` 要**明显低于旧题的 96%**")
    A("")
    A("配比目标（第一批 10 题）：`multihop 4 / contrast 3 / compute 3`")
    A("`compute` 的素材看上面标了 `[含数值]` 的 —— 检索拿数值 + `agent_tools.calculate` 串联。")
    A("")
    io.open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print(f"    已写出 {OUT_MD.name}（{len(L)} 行）")


# ============================================================
# 入口
# ============================================================
def cmd_show(idxs):
    """把指定 idx 的问答全文打到屏幕上（人工核对那一步要用）。"""
    titles, answers, _ = load_kb()
    for i in idxs:
        if not (0 <= i < len(titles)):
            print(f"idx {i} 越界（语料只有 0~{len(titles) - 1}）")
            continue
        print(f"\n{'=' * 70}\nidx {i}\n{'=' * 70}")
        print(f"问：{titles[i]}\n")
        print(f"答：\n{answers[i]}")


def main():
    tag = sys.argv[1].strip().lower() if len(sys.argv) > 1 else ""

    if tag == "show":
        idxs = [int(x) for x in sys.argv[2:]]
        if not idxs:
            print("用法：python probe_hard.py show 166 20937 …")
            raise SystemExit(2)
        cmd_show(idxs)
        return

    titles, answers, title2idxs = load_kb()
    print(f"语料：{len(titles)} 行 / {len(title2idxs)} 个不同标题"
          f"（重复标题 {len(titles) - len(title2idxs)} 处）")

    raw = {"multihop": [], "contrast": []}
    if RAW_JSON.exists():
        raw.update(json.load(io.open(RAW_JSON, encoding="utf-8")))

    if tag == "render":
        render(raw, titles, answers)
        return

    if tag not in ("", "titles", "multihop"):
        print(f"未知参数 {tag!r}。可用：''(两条都跑) / titles(只跑②) / multihop(只跑①)"
              f" / render / show")
        raise SystemExit(2)

    if tag in ("", "multihop"):
        # ---- 通道 ①：要 Milvus，先关网页 ----
        print("\n[通道①] 多跳素材 —— 需要 Milvus（如果卡住不动，多半是网页还开着，"
              "Milvus 单进程独占锁）")
        from ingest.OREantest import init_milvus_lite, load_embedding, load_reranker, COLLECTION_NAME
        my_embedding = load_embedding()
        client = init_milvus_lite()
        reranker = load_reranker()
        samples = pick_samples(titles, answers, N_SAMPLE, SEED)
        raw["multihop"] = mine_multihop(samples, titles, answers, title2idxs,
                                        client, COLLECTION_NAME, reranker, my_embedding)

    if tag in ("", "titles"):
        # ---- 通道 ②：纯本地，不碰 Milvus ----
        print("\n[通道②] 兄弟题素材 —— 纯本地，不需要 Milvus")
        idx = load_title_index(titles)
        raw["contrast"] = mine_contrast(idx, titles, answers)

    raw["meta"] = {"seed": SEED, "n_sample": N_SAMPLE, "relax_sim": RELAX_SIM,
                   "neigh": [NEIGH_LO, NEIGH_HI], "contrast_sim": CONTRAST_SIM}
    with io.open(RAW_JSON, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    print(f"    原始结果已存 {RAW_JSON.name}")

    render(raw, titles, answers)


if __name__ == "__main__":
    main()
