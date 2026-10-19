
# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import re
from collections import Counter
from pathlib import Path
import pickle
import sys

import jieba

from NLP.世界人名分类案例 import batch_size

jieba.setLogLevel(60)   # 关掉 jieba 启动时的提示噪音

# ===== 领域用户词典（正式姿势）=====
# 把 jieba 会切错的领域词放进同目录的 jieba_userdict.txt，一行一个词：
#     词语 词频 词性        ← 分隔必须是"单个空格"，jieba 不支持 # 注释行
#   词性可省（如只写：非破碎 10000）
# load_userdict 在切词(调用 lcut)之前把整份词典灌进 jieba。
# 文件路径用 __file__ 锚定，跟"从哪个目录启动"无关。
jieba.load_userdict(str(Path(__file__).resolve().parent / "jieba_userdict.txt"))

# ============================================================
# 第 1 步：切词。中文没有空格，必须先把句子切成一个个"词"
# ============================================================
def tokenize(text):
    text = jieba.lcut(text)
    #不保留标点符号的内容
    return  [i for i in text if re.search(r'[一-鿿A-Za-z0-9]', i)]

# ============================================================
# 第 2 步：BM25 打分器（类）
# ============================================================
class BM25:
    def __init__(self, docs_tokens):
        """
        建索引：把所有文档的"词表"收进来，提前算好每个词的稀有度 IDF。
        docs_tokens 是列表套列表：[[文档1的词...], [文档2的词...], ...]
        """
        # [[文档1的词...], [文档2的词...], ...]
        self.docs = docs_tokens
        # 文档总数
        self.N = len(docs_tokens)
        # 每篇文档的词数
        self.doc_len = [len(d) for d in docs_tokens]
        # 平均长度--所有词加起来除以文档数
        self.avgdl = sum(self.doc_len) / self.N

        # 两个经典经验值，正常不用动
        self.k1 = 1.2    # 心眼②：词频饱和系数
        self.b = 0.75    # 心眼③：长度惩罚力度

        # 统计每个词出现在多少篇文档里面
        df = Counter()
        # 遍历每一篇文档
        for doc in docs_tokens:
            # 遍历文档里的每个词
            for word in set(doc):
                # 统计这个词出现在多少篇文档里
                df[word] += 1

        # 心眼①：IDF 提前算好存成字典，用的时候直接查
        # 词在所有文档都有 → 分子≈0 → idf≈0（白搭）
        # 词只在个别文档有 → idf 很大（一撞就是铁证）
        #取出counter里的每一个词和出现文章数，计算他们的得分---总体得分
        self.idf = {term: _idf(self.N, count) for term, count in df.items()}
        # 取出每篇文章，记录词频
        self.tf = [Counter(doc) for doc in docs_tokens]

    def score(self,query_tokens,doc_i):
        """算"一句查询"对"第 doc_i 篇文档"的 BM25 分。

        对查询里每一个词：找它在文档里的出现次数 f，
          分 = IDF(稀有度) × 词频项(会饱和、会被文档长度打折)
        每个词贡献相加 = 总分。
        """
        # 第doc_i篇文档的词数
        length = self.doc_len[doc_i]
        total = 0.0
        # 遍历查询里的每一个词
        for term in query_tokens:
            # 取出这篇文档里的词频统计，取出对应的词，记录词数
            f = self.tf[doc_i].get(term, 0)
            # 如果这个词不在文档里，则跳过
            if f==0:
                continue
            # 取出这个词的全局得分
            idf = self.idf.get(term, 0)
            # 心眼②：f 越大分越高，但分母也有 f → 涨得越来越慢(饱和)
            # 心眼③：分母里 长度/平均长度 → 长文档的分被压小
            # 公式：这个词在这篇文档中的词数(f) + 1.2 * (1-0.75+0.75*这篇文档的长度/平均长度)
            demon = f + self.k1 * (1-self.b+self.b * length/self.avgdl)
            # 计算得分
            # 公式：这个词的全局得分 * (这个词在这篇文档中的词数(f)*(1.2 +1)) / demon
            total+= idf * (f * (self.k1 + 1)) / demon

        return total

    def search(self, query_tokens):
        """所有文档算一遍分，从高到低排好，返回 [(分, 文档下标), ...]"""
        # 遍历每一篇文档，以这个形式记录[(第i篇文档的得分，i)...]
        scored = [(self.score(query_tokens,i), i) for i in range(self.N)]
        # 按照得分从高到低排序
        scored.sort(key = lambda x:x[0] ,reverse=True)
        return scored

def _idf(N,df):
    import math
    """计算 IDF 值"""
    # 公式：ln( 1+(文档总数 - 出现次数 + 0.5) / (出现次数 + 0.5) )
    return math.log(1 + (N - df + 0.5) / (df + 0.5))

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
def iter_all_docs(client, collection_name):
    """从 Milvus 取出所有文档的 text 字段，生成 (id, text) 元组流。

    client: pymilvus.Client
    collection_name: str
    """
    it = client.query_iterator(
        collection_name,
        filter = "id >= 0" ,  # 过滤条件,就是全部都取出来
        output_fields=["id","text"] , # 输出的字段
        batch_size = 16384
    )
    while True:
        try:
            page =it.next()     #翻页
        except StopIteration:
            return
        if not page:
            return
        for row in page:
            # yield的用法：返回一个值，并暂停函数，下次调用从暂停处继续执行
            yield  row["id"], row["text"]  # 生成器，返回(id, text)

def build_full_index(client, collection_name):
    """
        一趟流式扫库：边翻页边切词，边填倒排表。
        返回 dict：
          postings : {词: [(doc_i, tf), ...]}   倒排表本体（tf=该篇出现次数）
          doc_ids  : [milvus 主键, ...]          第 doc_i 篇对应库里哪一行
          doc_len  : [每篇词数, ...]             心眼③ 长度归一要用
          N, avgdl : 文档总数 / 平均每篇词数
          idf      : {词: 稀有度}                df=len(postings[词])，有了 N 才能算
          k1, b    : 沿用玩具的两个经验值
        """
    # 记录词出现在那几篇文档里，以及词频
    postings = {}
    # 记录文档的 id
    doc_ids = []
    # 记录每篇文档的词数
    doc_len = []
    total_len = 0

    doc_i=0
    # 遍历一页，取出该页每个文档的 id 和 text
    for mid,text in iter_all_docs(client, collection_name):
        # 切词
        tokens = tokenize(text)
        # 记录id
        doc_ids.append(mid)
        # 记录词数
        doc_len.append(len(tokens))
        # 叠加词数
        total_len+=len(tokens)
        # 记录这篇文档的词频
        tf = Counter(tokens)
        # 遍历每一个词以及词频
        for term,f in tf.items():
            #setdefault的用法：如果term在postings里，则返回term的值，否则返回[]并记录到postings[term]
            postings.setdefault(term, []).append((doc_i, f))
        #记录文档数
        doc_i += 1
        if doc_i % 50000 == 0:
            print(f"    已扫 {doc_i} 篇…", flush=True)

    N = doc_i
    # 计算平均词数
    avgdl = total_len / N if N else 1.0
    idf = {term: _idf(N, len(docs)) for term, docs in postings.items()}
    return {
        "postings": postings,
        "doc_ids": doc_ids,
        "doc_len": doc_len,
        "N": N,
        "avgdl": avgdl,
        "idf": idf,
        "k1": 1.2,
        "b": 0.75,
    }

def full_search(index,query_tokens,top_k = 8):
    """在倒排表上给一句查询打分，返回前 top_k 的 (doc_i, bm25分)。

       和玩具 score() 是同一套公式，区别只在遍历方式：
       玩具把每篇都过一遍 → 全量版只顺着每个查询词的倒排表碰命中篇。
       """
    #累计分
    scores = {}
    # 遍历查询里的每一个词
    for term in query_tokens:
        # 取出这个词的倒排表，得到文章编号和词频
        for doc_i ,f in index["postings"].get(term, ()):
            # 取出这篇文档的词数
            length = index["doc_len"][doc_i]
            # 计算分母
            demon = f+index["k1"] * (1-index["b"]+index["b"] * length/index["avgdl"])
            # 计算得分
            scores[doc_i] = scores.get(doc_i,0.0) + index["idf"][term] * (f * (index["k1"] + 1)) / demon
    # 按分从高到低排序
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(doc_i,sc) for doc_i,sc in ranked[:top_k]]  # 返回前 top_k 个 (doc_i, 分)

def index_path(collection_name):
    """索引 pickle 固定放 data/ 下，文件名跟着集合走（换库不串）。"""
    return Path(__file__).resolve().parent / "data" / f"bm25_{collection_name}.pkl"

def bm25_hits(client, collection_name, index, query_text, top_k=8):
    """BM25 单路检索，返回给"混合检索"用的标准扁平 dict 列表（可与向量路同喂 rrf_fuse_lists）。

       返回 [{id, title, text, source}, ...]，顺序即 BM25 相关度从高到低。
       只回 top_k 篇的元数据：先用 doc_i → doc_ids 换回 milvus 主键，再 client.get 拿正文。
       """
    # [(doc_i, 分), ...]
    ranked = full_search(index, tokenize(query_text), top_k)
    # 取出文档id
    ids = [index["doc_ids"][di] for di, _ in ranked]
    if not ids:
        return []
    got = client.get(collection_name,ids=ids, output_fields=["id", "title", "text", "source"])
    # 取出文档内容，记录到 by_id
    by_id = {g["id"]: g for g in got}
    hits = []
    for di,_ in ranked:
        g = by_id.get(index["doc_ids"][di])
        if g is None:
            continue
        hits.append({"id": g["id"],
                     "title": g.get("title", ""),
                     "text": g["text"],
                     "source": g.get("source", "")}
    )
    return hits

def cmd_full():
    """python bm25.py full [--rebuild] —— 从真库建全量倒排索引并存 pickle。"""
    from ingest.OREantest import init_milvus_lite, COLLECTION_NAME
    client = init_milvus_lite()

    collection = COLLECTION_NAME
    p = index_path(collection)
    # 如果存在索引文件且不带 --rebuild 参数，则直接加载
    if p.exists() and "--rebuild" not in sys.argv:
        print(f"已有索引 {p.name}，直接复用（想重建加 --rebuild）")
        return
    print(f"[BM25] 全量建索引：集合 {collection}，边翻页边切词…（要等几分钟）")
    # 建索引
    index = build_full_index(client, collection)
    # 保存索引文件
    p.parent.mkdir(parents=True, exist_ok=True)
    # 打开文件
    with open(p, "wb") as f:
        # 写入索引
        pickle.dump(index, f)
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
        print(f"索引 {p.name} 不存在，请先运行 full 命令建索引")
        return
    # 加载索引文件
    with open(p, "rb") as fh:
        # 加载索引
        index = pickle.load(fh)



# 测试
if __name__ == "__main__":
    # text = "这是一个测试。这是第二个句子。这是第三个句子。"
    # tokens_text = tokenize(text)
    # query = "这是第几个句子"
    # tokens_query = tokenize(query)
    # print(tokens_text)
    # print(tokens_query)
    # bm = BM25([tokens_text])
    # total = bm.score(tokens_query,0)
    # print(total)
    DOCS = [
        ("D0 海啸", "海啸是海底地震引发的巨大海浪，能快速冲上陆地。"),
        ("D1 破碎(短)", "波浪破碎会把动能转化成湍流，增强海洋上层的混合。"),
        ("D2 波浪(长)", "波浪对海洋的影响非常广泛。波浪在近岸破碎，驱动沿岸流；波浪扬起海底泥沙；"
                        "波浪与风一起搅拌海洋上层；波浪的能量在海面扩散，海洋上层的海水在波浪长期作用下"
                        "不断上下混合。可以说，波浪对海洋上层混合的贡献，一直是海洋学研究的重点。"),
        ("D3 非破碎", "非破碎的波浪同样能搅动海洋上层，促进湍流混合。"),
        ("D4 温跃层", "温跃层附近的密度差会抑制上下水团的交换，影响海洋混合的深度。"),
    ]

    QUERIES = [
        "波浪破碎如何影响海洋上层的混合？",  # 语义上 D1 最该中；D2 词全有但长而啰嗦
        "非破碎的波浪能促进海洋混合吗？",  # 稀有词"非破碎" → D3 该登顶
        "海啸和海浪有什么区别？",  # 只有 D0 同时有 海啸/海浪
    ]
    docs_tokens = [tokenize(doc[1]) for doc in DOCS]
    query_tokens = [tokenize(query) for query in QUERIES]
    print(docs_tokens)
    print(query_tokens)
    bm = BM25(docs_tokens)
    # 第一个query对每一个doc的分
    print("第一个query对每一个doc的分")
    for i in range(len(docs_tokens)):
        first_scored = bm.score(query_tokens[0],i)
        print(DOCS[i][0],":",first_scored)
    # 第二个query对每一个doc的分
    print("第二个query对每一个doc的分")
    for i in range(len(docs_tokens)):
        second_scored = bm.score(query_tokens[1],i)
        print(DOCS[i][0],":",second_scored)
    # 第三个query对每一个doc的分
    print("第三个query对每一个doc的分")
    for i in range(len(docs_tokens)):
        third_scored = bm.score(query_tokens[2],i)
        print(DOCS[i][0],":",third_scored)
    search_scored = bm.search(query_tokens[0])
    print("search_scored:",search_scored)
    print(bm.idf)























