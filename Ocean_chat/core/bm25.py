# -*- coding: utf-8 -*-
"""
bm25.py —— 从零手写 BM25（迷你版，先理解，再放大）

上半部分：给你 5 句玩具语料，展示 BM25 的三个"心眼"怎么工作：
  ① 词有贵贱(稀有度)  → IDF：烂大街的词权重≈0，稀有的词一撞就高分
  ② 次数会饱和        → k1：同一个词出现再多，加分也是越来越慢
  ③ 长文档要吃亏      → b + 平均长度：越长越容易"碰巧"提到查询词
下半部分：放大到真库(ocean_knowledge_v2 的 223k chunk)——倒排索引 + pickle 存盘 + 探针。

用法：
    python bm25.py            # 玩具 demo（默认，讲清楚 BM25 的三个心眼）
    python bm25.py full       # 全量：从真库切词建"倒排 BM25"索引，存成 pickle
    python bm25.py full --rebuild   # 强制重建（有缓存索引时默认直接复用旧的）
    python bm25.py probe      # 探针：尺子漏掉的题，看纯 BM25 单路能不能捞回 top-8

    ★ 加 --field title 可以改建在"标题"上的索引（B1 复活赛用的那份）：
    python bm25.py full --field title          # 建标题索引 → bm25_ocean_knowledge_v2_title.pkl
    python bm25.py full --field title --rebuild

  两份索引互不干扰（文件名带后缀），老的正文索引一字未动。

"""
import re
from collections import Counter
from pathlib import Path
import pickle
import sys

import jieba

jieba.setLogLevel(60)   # 关掉 jieba 启动时的提示噪音

# ===== 领域用户词典（正式姿势）=====
# 把 jieba 会切错的领域词放进同目录的 jieba_userdict.txt，一行一个词：
#     词语 词频 词性        ← 分隔必须是"单个空格"，jieba 不支持 # 注释行
#   词性可省（如只写：非破碎 10000）
# load_userdict 在切词(调用 lcut)之前把整份词典灌进 jieba。
# 文件路径用 __file__ 锚定，跟"从哪个目录启动"无关。
jieba.load_userdict(str(Path(__file__).resolve().parent.parent / "jieba_userdict.txt"))


# ============================================================
# 第 1 步：切词。中文没有空格，必须先把句子切成一个个"词"
# ============================================================
def tokenize(text: str):
    """把一句话切成词列表，丢掉标点、只留中英文/数字。

    jieba.lcut 是"精确切词"，把句子按词典切成最小合理单元：
        '波浪破碎会把动能转化成湍流'  → 波浪/破碎/会/把/动能/转化成/湍流
    """
    tokens = jieba.lcut(text)
    # 只保留"包含至少一个汉字或字母数字"的token，这样 '，' '。' '的' 里的符号就被滤掉
    # （'的' 这种字还会保留——它到处都是，正好拿来讲 IDF≈0）
    return [t for t in tokens if re.search(r'[一-鿿A-Za-z0-9]', t)]


# ============================================================
# 第 2 步：BM25 打分器（类）
# ============================================================
class BM25:
    def __init__(self, docs_tokens):
        """
        建索引：把所有文档的"词表"收进来，提前算好每个词的稀有度 IDF。
        docs_tokens 是列表套列表：[[文档1的词...], [文档2的词...], ...]
        """
        self.docs = docs_tokens
        self.N = len(docs_tokens)                    # 文档总数
        self.doc_len = [len(d) for d in docs_tokens] # 每篇文档的长度(词数)
        self.avgdl = sum(self.doc_len) / self.N      # 平均长度 —— 心眼③要用

        # 两个经典经验值，正常不用动
        self.k1 = 1.2    # 心眼②：词频饱和系数
        self.b = 0.75    # 心眼③：长度惩罚力度

        # 统计每个词出现在几篇文档里(df)，词越少文档有 → 越稀有
        df = Counter()
        for doc in docs_tokens:
            for term in set(doc):     # set：同一篇里出现多次只算"出现过"一次
                df[term] += 1

        # 心眼①：IDF 提前算好存成字 典，用的时候直接查
        # 词在所有文档都有 → 分子≈0 → idf≈0（白搭）
        # 词只在个别文档有 → idf 很大（一撞就是铁证）
        self.idf = {term: _idf(self.N, count) for term, count in df.items()}

        # 每篇文档的词频表 tf[i]：{'词': 出现几次} —— 心眼②要用
        self.tf = [Counter(doc) for doc in docs_tokens]

    def score(self, query_tokens, doc_i):
        """算"一句查询"对"第 doc_i 篇文档"的 BM25 分。

        对查询里每一个词：找它在文档里的出现次数 f，
          分 = IDF(稀有度) × 词频项(会饱和、会被文档长度打折)
        每个词贡献相加 = 总分。
        """
        length = self.doc_len[doc_i]   # 这篇文档多长(词数)
        total = 0.0
        for term in query_tokens:
            f = self.tf[doc_i].get(term, 0)   # 这个词在这篇文档出现几次
            if f == 0:
                continue                      # 文档里没这个词 → 这个词不贡献
            idf = self.idf.get(term, 0.0)     # 稀有度权重（心眼①）

            # 心眼②：f 越大分越高，但分母也有 f → 涨得越来越慢(饱和)
            # 心眼③：分母里 长度/平均长度 → 长文档的分被压小
            denom = f + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            total += idf * (f * (self.k1 + 1)) / denom
        return total

    def search(self, query_tokens):
        """所有文档算一遍分，从高到低排好，返回 [(分, 文档下标), ...]"""
        scored = [(self.score(query_tokens, i), i) for i in range(self.N)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored


def _idf(N, df):
    """经典 BM25 的 IDF。+0.5/+0.5 是平滑项，避免除零和负数。"""
    import math
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


# ============================================================
# 第 3 步：玩具语料 + 演示
# ============================================================
DOCS = [
    ("D0 海啸",  "海啸是海底地震引发的巨大海浪，能快速冲上陆地。"),
    ("D1 破碎(短)", "波浪破碎会把动能转化成湍流，增强海洋上层的混合。"),
    ("D2 波浪(长)", "波浪对海洋的影响非常广泛。波浪在近岸破碎，驱动沿岸流；波浪扬起海底泥沙；"
                   "波浪与风一起搅拌海洋上层；波浪的能量在海面扩散，海洋上层的海水在波浪长期作用下"
                   "不断上下混合。可以说，波浪对海洋上层混合的贡献，一直是海洋学研究的重点。"),
    ("D3 非破碎", "非破碎的波浪同样能搅动海洋上层，促进湍流混合。"),
    ("D4 温跃层", "温跃层附近的密度差会抑制上下水团的交换，影响海洋混合的深度。"),
]

QUERIES = [
    "波浪破碎如何影响海洋上层的混合？",   # 语义上 D1 最该中；D2 词全有但长而啰嗦
    "非破碎的波浪能促进海洋混合吗？",     # 稀有词"非破碎" → D3 该登顶
    "海啸和海浪有什么区别？",            # 只有 D0 同时有 海啸/海浪
]


def show_idf(idf):
    """打印几个词的稀有度，直观看到 心眼①"""
    for w in ["的", "海洋", "波浪", "混合", "海啸", "非破碎", "温跃层"]:
        print(f"    {w:<5} idf = {idf.get(w, 0.0):.3f}")


def main():
    # 建索引
    docs_tokens = [tokenize(text) for _, text in DOCS]

    print("=" * 70)
    print("先把语料切词，看看每篇的'词表'长啥样：")
    for (name, _), toks in zip(DOCS, docs_tokens):
        print(f"  {name:<8} {len(toks):>2}词  {' / '.join(toks)}")

    bm = BM25(docs_tokens)

    print("\n" + "=" * 70)
    print("心眼① 稀有度 IDF：'的''海洋'烂大街 → 分≈0；'非破碎''温跃层'稀有 → 高分")
    show_idf(bm.idf)

    print("\n" + "=" * 70)
    for q in QUERIES:
        q_tokens = tokenize(q)
        print(f"\n查询：{q}")
        print(f"  切词 → {' / '.join(q_tokens)}")
        ranked = bm.search(q_tokens)
        print("  BM25 排序结果：", ranked)
        for score, i in ranked:
            mark = " ◀ 最高分" if i == ranked[0][1] else ""
            print(f"    {score:6.3f}  {DOCS[i][0]:<8} {DOCS[i][1][:30]}...{mark}")


# ============================================================
# 第 4 步：放大到真库 —— 全量倒排 BM25（answer 你最初的问题）
# ------------------------------------------------------------
# 玩具版把"每篇的整张词表"留在内存里，22 万篇照搬会爆内存。
# 全量版用教科书标准结构【倒排索引 postings】：
#     postings[词] = [(第几篇, 那篇里出现几次), ...]
# 打分时只顺着查询词，去碰"真正含有这个词的少数几篇"，而不是全库扫。
#
# 你怎么把 223k 条 text 全取出来？看 iter_all_docs：
#     client.query_iterator(...) 自动分页翻完整库（每页上限 16384），
#     一页一页 yield 出去 → 取数内存是"一页"的量，不是整库。
# 注意 batch_size 超过 16384 会直接报错，这是 pymilvus 写死的上限。
# ============================================================


def iter_all_docs(client, collection_name, fields=("id", "text")):
    """翻页把整库每一行吐出来（生成器，不整库囤内存）。

    `fields` 决定取哪几列 —— B1 复活赛要建"建在 title 上"的索引，
    就得把 title 也取出来（默认还是老的 id+text，行为不变）。
    """
    fields = list(fields)
    it = client.query_iterator(
        collection_name,
        filter="id >= 0",                  # id>=0 = 所有行
        output_fields=fields,
        batch_size=16384,
    )
    while True:
        try:
            page = it.next()               # 一页最多 batch_size 条
        except StopIteration:              # 不同 pymilvus 版本：到底可能抛异常
            return
        if not page:                       # 也可能返回空页代表到底
            return
        for row in page:
            yield tuple(row[f] for f in fields)   # 只给要的列，成对/成组给


def build_full_index(client, collection_name, field="text"):
    """
    一趟流式扫库：边翻页边切词，边填倒排表。

    `field` = 把**哪一列**切成词。
      "text"  → 老的正文索引（A/B 阶段用，B1 失败的那版）
      "title" → ★ 复活赛版。B1 失败的根因是"gold 是标题，可关键词路却在给正文投票"
                —— 索引和裁判看的东西不是同一个（见 MEMO 的 B1 复盘）。

    ★ 建 title 索引时**必须按 title 去重**：库是 chunk 级的（22 万条），
      同一个 QA 的兄弟 chunk 全带着一模一样的 title（平均 4.5 条）。
      不去重的话：① 词表统计被同一个问题重复计数、df/idf 全偏；
      ② 检索时一条命中会在倒排表里冒出 4~5 个 doc_i，top-8 被**同一个问题**占满。
      去重后 doc_ids[doc_i] 指向该 title 的**第一个 chunk**（正文开头，主干信息在这）。

    返回 dict：
      postings : {词: [(doc_i, tf), ...]}   倒排表本体（tf=该篇出现次数）
      doc_ids  : [milvus 主键, ...]          第 doc_i 篇对应库里哪一行
      doc_len  : [每篇词数, ...]             心眼③ 长度归一要用
      N, avgdl : 文档总数 / 平均每篇词数
      idf      : {词: 稀有度}                df=len(postings[词])，有了 N 才能算
      k1, b    : 沿用玩具的两个经验值
      field    : ★ 这份索引建在哪一列上 —— 落盘时一起存，免得拿错
    """
    postings = {}          # 词 -> [(doc_i, tf), ...]
    doc_ids = []           # doc_i -> milvus 主键（取回 text 后靠它回查 title/source）
    doc_len = []           # 每篇切出几个词
    total_len = 0
    seen = set()           # 只有 field=="title" 时用：已经收过的 title
    skipped = 0

    doc_i = 0
    for mid, val in iter_all_docs(client, collection_name, ("id", field)):
        if field == "title":
            if val in seen:                # 兄弟 chunk：同一个问题，跳过
                skipped += 1
                continue
            seen.add(val)
        tokens = tokenize(val)
        doc_ids.append(mid)
        doc_len.append(len(tokens))
        total_len += len(tokens)
        tf = Counter(tokens)                       # 这篇每种词各几次
        for term, f in tf.items():
            postings.setdefault(term, []).append((doc_i, f))   # 一个词一篇只记一条
        doc_i += 1
        if doc_i % 50000 == 0:
            print(f"    已扫 {doc_i} 篇…", flush=True)

    N = doc_i
    avgdl = total_len / N if N else 1.0
    # df(词) = 含该词的文档数 = len(postings[词])；N 知道了才能算 idf（心眼①）
    idf = {term: _idf(N, len(lst)) for term, lst in postings.items()}
    if field == "title":
        print(f"    （按 title 去重：跳过 {skipped} 个兄弟 chunk，实际 {N} 篇）", flush=True)
    return {
        "postings": postings,
        "doc_ids": doc_ids,
        "doc_len": doc_len,
        "N": N,
        "avgdl": avgdl,
        "idf": idf,
        "k1": 1.2,
        "b": 0.75,
        "field": field,                        # ★ 记账：这份索引建在哪一列
    }


def full_search(index, query_tokens, top_k=8):
    """在倒排表上给一句查询打分，返回前 top_k 的 (doc_i, bm25分)。

    和玩具 score() 是同一套公式，区别只在遍历方式：
    玩具把每篇都过一遍 → 全量版只顺着每个查询词的倒排表碰命中篇。
    """
    scores = {}                                  # doc_i -> 累计分
    for term in query_tokens:
        for doc_i, f in index["postings"].get(term, ()):
            length = index["doc_len"][doc_i]
            denom = f + index["k1"] * (1 - index["b"] + index["b"] * length / index["avgdl"])
            scores[doc_i] = scores.get(doc_i, 0.0) + index["idf"][term] * (f * (index["k1"] + 1)) / denom
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(doc_i, sc) for doc_i, sc in ranked[:top_k]]


def index_path(collection_name, field="text"):
    """索引 pickle 固定放 data/ 下，文件名跟着集合走（换库不串）。

    ★ 文件名**必须带上 field**：正文索引和标题索引是两份不同的东西，
      共用文件名会把对方覆盖掉 —— 而 `bm25.py probe` 那套探针还在用正文索引。
      "" 后缀保持老名字不变（`bm25_ocean_knowledge_v2.pkl`），
      免得已经建好的那份要重建。
    """
    suffix = "" if field == "text" else f"_{field}"
    return Path(__file__).resolve().parent.parent / "data" / f"bm25_{collection_name}{suffix}.pkl"


def bm25_hits(client, collection_name, index, query_text, top_k=8):
    """BM25 单路检索，返回给"混合检索"用的标准扁平 dict 列表（可与向量路同喂 rrf_fuse_lists）。

    返回 [{id, title, text, source}, ...]，顺序即 BM25 相关度从高到低。
    只回 top_k 篇的元数据：先用 doc_i → doc_ids 换回 milvus 主键，再 client.get 拿正文。
    """
    ranked = full_search(index, tokenize(query_text), top_k)      # [(doc_i, 分), ...]
    ids = [index["doc_ids"][di] for di, _ in ranked]
    if not ids:
        return []
    got = client.get(collection_name, ids=ids,
                     output_fields=["id", "title", "text", "source"])
    by_id = {g["id"]: g for g in got}
    hits = []
    for di, _ in ranked:                          # 保持 full_search 的排名顺序
        g = by_id.get(index["doc_ids"][di])
        if g is None:                             # 防御：库里查不到就跳过
            continue
        hits.append({"id": g["id"],
                     "title": g.get("title", ""),
                     "text": g.get("text", ""),
                     "source": g.get("source", "")})
    return hits


def cmd_full(field="text"):
    """python bm25.py full [text|title] [--rebuild] —— 从真库建全量倒排索引并存 pickle。

    field 省略 = "text"（老的正文索引，行为一字不变）。
    field = "title" 就是 B1 复活赛那份 —— 按 title 去重，约 5 万篇，比正文版快得多。
    """
    from ingest.OREantest import init_milvus_lite, COLLECTION_NAME
    client = init_milvus_lite()
    collection = COLLECTION_NAME
    p = index_path(collection, field)
    if p.exists() and "--rebuild" not in sys.argv:
        print(f"已有索引 {p.name}，直接复用（想重建加 --rebuild）")
        return
    print(f"[BM25] 全量建索引：集合 {collection}，建在 [{field}] 上，边翻页边切词…")
    if field == "title":
        print("       title 版按 title 去重，实际约 5 万篇（正文版是 22 万 chunk）")
    index = build_full_index(client, collection, field)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fh:
        pickle.dump(index, fh)
    print(f"[BM25] 完成：文档 {index['N']} 篇，词表 {len(index['postings'])} 个")
    print(f"[BM25] 已存 {p}")


def cmd_probe():
    """python bm25.py probe —— 尺子漏的题，用纯 BM25 再搜一遍看能不能捞回。"""
    import csv
    from ingest.OREantest import init_milvus_lite, COLLECTION_NAME
    from eval.eval_retrieval import find_gold_rank

    client = init_milvus_lite()
    collection = COLLECTION_NAME
    p = index_path(collection)
    if not p.exists():
        print(f"还没有索引，先跑：python bm25.py full")
        return
    with open(p, "rb") as fh:
        index = pickle.load(fh)

    # 找尺子当前漏掉的题 = eval CSV 里 rrf 两列都空（A5 之后的 miss）
    here = Path(__file__).resolve().parent.parent
    misses = []
    with open(here / "eval" / "eval_result_retrieval.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("rrf_strict") and not row.get("rrf_relaxed"):
                misses.append(row)
    if not misses:
        print("没有 RRF 漏的题，探针没目标")
        return

    print(f"RRF 目前漏了 {len(misses)} 题，看纯 BM25 单路能不能捞回：\n")
    for m in misses:
        q = m["question"]
        gold = m["gold_title"]
        top = full_search(index, tokenize(q), top_k=8)              # [(doc_i, 分)]
        ids = [index["doc_ids"][di] for di, _ in top]
        got = client.get(collection, ids=ids, output_fields=["id", "title"]) if ids else []
        by_id = {g["id"]: g for g in got}
        titles = [by_id[i]["title"] for i in ids if i in by_id]      # 按命中顺序排好
        strict, relaxed = find_gold_rank(titles, gold)               # 复用尺子的判定
        verdict = (f"捞回！严格@{strict} / 宽松@{relaxed}" if strict is not None or relaxed is not None
                   else "BM25 前8也没中")
        print(f"[idx {m['idx']}] {verdict}")
        print(f"    提问: {q[:45]}")
        print(f"    gold: {gold[:45]}")
        for r, (di, sc) in enumerate(top, 1):
            t = by_id[index["doc_ids"][di]].get("title", "") if index["doc_ids"][di] in by_id else ""
            print(f"      {r}. {sc:7.3f}  {t[:40]}")
        print()


def _get_field():
    """从命令行抠出 --field 的值，没写就是 "text"。写法：--field title 或 --field=title"""
    argv = sys.argv[2:]
    for i, a in enumerate(argv):
        if a == "--field":
            return argv[i + 1] if i + 1 < len(argv) else "text"
        if a.startswith("--field="):
            return a.split("=", 1)[1]
    return "text"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        main()
    elif cmd == "full":
        field = _get_field()
        if field not in ("text", "title"):
            print(f"字段只能是 text 或 title，你给的是 {field!r}")
            raise SystemExit(2)
        cmd_full(field)
    elif cmd == "probe":
        cmd_probe()
    else:
        print(__doc__.split("用法：")[1].strip())