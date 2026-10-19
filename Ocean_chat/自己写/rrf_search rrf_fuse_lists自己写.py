
# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))



def rrf_search(client, collection_name, query_emb, top_k=8, each_k=8, rrf_k=60):
    """双路向量检索 + RRF(倒数排名融合) 合并，返回前 top_k 条chunk。

    为什么双路：vector字段=答案内容语义；title_vector字段=原问题语义。
    只搜内容，出题角度换一换就丢了；加上"原问题"这条路，能先把"整道QA"找回来。
    RRF不拼原始分(两个字段的分数范围不可比)，只按各自排名给 1/(rrf_k+名次)，再相加排序。
    两个字段同属bge同一个向量空间，所以 query_emb 传一份即可，拿它分头去两个字段搜。
    :param client: qdrant_client  数据库连接
    :param collection_name: 集合名
    :param query_emb: 查询向量，也就是用户的问题的向量
    :param top_k: 每路检索返回的条数，也就是从集合中返回的条数
    :param each_k: 每路检索返回的条数，也就是从集合中返回的条数
    :param rrf_k: RRF参数
    """
    # 按什么指标查找——————内积,8个聚类
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}
    # 把查询向量转为python列表, hasattr判断query_emb是否有tolist属性
    query = query_emb.tolist() if hasattr(query_emb, "tolist") else query_emb
    field_hits = []
    # 双路查找，分别为正文vector和title vector
    for anns_field in ("vector", "title_vector"):
        # 连接数据库查询
        res = client.search(
            collection_name = collection_name,   # 集合名
            data = [query],    #查询键
            anns_field = anns_field,    # 按对应需求查找
            search_params = search_params,   # 查询指标，按内积，去最近的8个聚类里找
            limit = each_k,    # 每路检索返回的条数
            output_fields=["text", "source", "title"],    # 输出字段, 要正文、文件来源、标题

        )
        # res 返回出来的是[[h1,h2..],[h1,h2..],....]
        field_hits.append(res[0])

    # 用chunk的id当身份：同一id出现在几路里，它的RRF分就累加几份 → 双路都命中的chunk会明显靠前
    score_map = {}
    # 遍历每路的检索结果
    for hits in field_hits:
        # 遍历本条检索结果
        for rank, hit in enumerate(hits, start=1):
            ent = hit["entity"]     # entity是返回的内容
            cid = hit["id"]     # id是chunk的id
            # 如果id不在score_map里，就加一个
            if cid not in score_map:
                score_map[cid] = {"id": cid, "score": 0.0,   # id 给 C1 拼接用（见 rerank_search 里的说明）
                                  "text": ent["text"], "title": ent["title"], "source": ent["source"]}
            # 累加RRF分，越靠前，分越高
            score_map[cid]["score"] += 1.0 / (rrf_k + rank)

    # 按得分排序
    fused = sorted(score_map.values(), key=lambda x: x["score"], reverse=True)
    # 返回前top_k条
    return fused[:top_k]


# 不同于rrf_search , 这里即使BM25里面没有("text", "title", "source")这些信息，只要有ID，就可以加得分
def rrf_fuse_lists(hit_lists, top_k=8, rrf_k=60):
    """把 N 路"已各自排好序的命中列表"融合成一份 top_k（RRF 多路版）。

    跟 rrf_search 是同一套 RRF 公式，区别只在输入形态：
      这里每路已经是平铺的 dict 列表，元素至少要带 'id' 当身份，
      可附带 title/text/source 元数据，按该路相关度从高到低排好。
    于是"BM25 路"这种不是从向量字段搜来的结果，也能一起融进来。
    """
    score_map = {}
    # 遍历每路的检索结果
    for hits in hit_lists:
        # 遍历本条检索结果
        for rank, hit in enumerate(hits, start=1):
            # 如果id不在score_map里，就加一个
            cid = hit["id"]
            if cid not in score_map:
                score_map[cid] = {"id": cid, "score": 0.0}
                # 首次见到这个id：把元数据抄进来（之后的来路只加分，不再覆盖）
                for k in ("text", "title", "source"):
                    if k in hit:
                        score_map[cid][k] = hit[k]
            score_map[cid]["score"] += 1.0 / (rrf_k + rank)  # RRF核心公式

    fused = sorted(score_map.values(), key=lambda x: x["score"], reverse=True)
    return fused[:top_k]

