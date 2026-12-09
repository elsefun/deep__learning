# -*- coding: utf-8 -*-
"""检索：查询 → 双路向量 + BM25 补料 → 精排 → 拼份 → 裁预算。

★ client / my_embedding / collection_name 是"启动期才有"的模块全局，
  由 main_web 在初始化之后**绑定进来**（见 main_web 的 retrieval 绑定段）。
  保持裸名字而不是走 runtime 属性，是为了让尺子能直接塞假货进来测回退逻辑。
"""
from app.config import ENGINE
from core import applog
from core.context_builder import build_context, recall_for
from ingest.OREantest import (BM25_POOL_PROD, COLLECTION_NAME, get_batch_embedding,
                              rerank_search, rrf_search)
if ENGINE == "online":
    from engines.Ocean_RAG_online import RAG_CONTEXT_BUDGET
else:
    from engines.Ocean_RAG import RAG_CONTEXT_BUDGET

client = None
my_embedding = None
collection_name = COLLECTION_NAME   # 老代码的别名，保持一致


def rag_pipeline(user_query:str, top_k=8):
    """
    复用逻辑 -- 用户输入 -- 判断是否需要激活RAG -- 调用RAG模型 -- 返回结果
    :param user_query: 检索用的查询词（路由给的，未必等于用户原话）
    :param top_k: 要几**份**资料；由路由决定（见 TOOLS 里 search_knowledge 的参数）。
                  ⚠️ C1 之后语义变了：以前是"几条 chunk"，现在是"几份不同资料"——
                  一份可能由原文里相邻的好几块拼成（近一半坑位原本是同一道题的碎片）。
    :return: (retrieved_chunks, context_text, retrieval_path)
             retrieval_path 是 "rerank" 或 "rrf_fallback"（C3 加的）—— 让调用方能把
             "这次走的是哪条检索路"记进日志。
             ⚠️ 为什么走**返回值**而不是模块全局：步骤 4 之后本函数跑在线程池里，
                两个并发请求会同时进来；用全局变量的话，A 请求可能读到 B 请求的路径。
                （这是 C3 顺手排除掉的一个坑 —— 改 async→def 会让"全局变量"这类
                 隐患从"平时没事"变成"真的会撞"。）
             ⚠️ eval_generation.py 的 retrieve() 早就是"返回 (结果, 走的哪条路)"这个
                形状了，这里跟它保持一致。
    """
    query_emb = get_batch_embedding([user_query],my_embedding)[0]
    # C1：先把召回放大到"够拼出 top_k 份"的深度（实测约 4 条候选才拼得出 1 份资料）。
    # 放大**不花额外时间**：精排对整个池子一次算完，最后切几刀都一样（尺子量过）。
    recall_n = recall_for(top_k)
    # B2 rerank检索：content + question 双路各召回 recall_n 条合成候选池，
    # 再让 bge-reranker-v2-m3 读 "用户提问 + (chunk标题+正文)" 精排
    # (尺子实测：hit@1 76%→96%，hit@3/hit@8→100%；27565 由 @7 提到第1名)
    retrieval_path = "rerank"
    try:
        # bm25_pool：B1 复活赛（2026-09-19 上线）。BM25 命中**只往候选池里加，不投票** ——
        # 它加进来的每条都要跟别人一样过精排才可能进前 8，所以挤不掉谁。
        # 难题集实测：all@8 80%→100%、recall@8 85%→100%、挤掉 0 题。
        # 用的是 title 版索引（72MB 内存），**不是** B1 那份正文索引（958MB，装不下）。
        hits = rerank_search(client, collection_name, query_emb, user_query, top_k=recall_n,
                             bm25_pool=BM25_POOL_PROD)
    except Exception as e:
        # 兜底：reranker 首次加载/推理失败（如显存不足）时回退 A5 双路 RRF，服务不中断。
        # 注意 RRF 路也把 id 带出来了，所以它照样能拼接 —— 两条路的组装方式完全一样。
        # each_k 必须跟主路一样放大：rrf_search 的默认 each_k=8 意思是"每路只粗召回 8 条"，
        # 两路去重后最多 16 条，按每份约 2.46 块算连 6 份都拼不出（上面第 488 行注释说的
        # "放大到够拼出 top_k 份的深度"，在 try 分支做到了，except 分支原先漏了）。
        #
        # ★ C3：这次回退**必须自报家门**。它是本项目最典型的"降级伪装成正常" ——
        #   rerank→RRF 会让 hit@1 从 96% 掉到 76%（尺子实测），但答出来的东西长得
        #   一模一样：用户看不出来，日志里也查不到，于是"这几天回答质量怎么下降了"
        #   变成一个查不出原因的问题。正面榜样是同文件的 by_fallback（路由兜底会标记）。
        retrieval_path = "rrf_fallback"
        print(f"[rag_pipeline] rerank 失败，回退双路 RRF：{e}")
        applog.log_degraded("rerank 失败 → 回退双路 RRF（检索质量 hit@1 96%→76%）", repr(e))
        hits = rrf_search(client, collection_name, query_emb, top_k=recall_n, each_k=recall_n)

    # C1：拼接（同 title 且 id 差 1）→ 取前 top_k 份 → 按块裁到预算内。
    # 预算 RAG_CONTEXT_BUDGET 来自引擎（云端 12000 / 本地 6000，由上面的 import * 带进来）。
    built = build_context(hits, top_n=top_k, budget=RAG_CONTEXT_BUDGET)
    # 前端展示：一条 = 一**份**资料，不是一条 chunk。
    # 溯源标 title（原问题）而不是 source —— source 是数据文件路径，对用户零信息量。
    retrieved_chunks = [{
        "title": g["title"],
        "score": round(float(g["score"]), 4),
        "n_merged": g["n_merged"],   # 由几块拼成（1 = 没拼上）；前端显示"k段合并"
        "ids": g["ids"],             # 参与拼接的 chunk id，出问题时靠它回查
        "text": g["text"],
    } for g in built["groups"]]
    return retrieved_chunks, built["context"], retrieval_path

