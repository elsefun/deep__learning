# -*- coding: utf-8 -*-
"""
dl_reranker.py —— 一次性下载 B2 用的重排模型 BAAI/bge-reranker-v2-m3
到本项目 huggingface_cache（F 盘，不碰 C 盘）。下完即可永久离线使用。

模型：多语交叉编码器(cross-encoder)，~568M 参数
作用：给"候选池"里每对 (提问, chunk正文) 打一个精确相关分，精排一轮
用法：联网状态下跑一次，看它把下面两句里哪个排更高：
    ../venv/Scripts/python.exe dl_reranker.py
"""
import os
import torch

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'   # 走镜像，跟 OREantest 一致

# 跟 bge-small 共用一个缓存目录：句子变换器按"模型名"去这里找，找到就不联网
CACHE = r"F:\deep learning__venv\Ocean_chat\huggingface_cache"
MODEL = "BAAI/bge-reranker-v2-m3"


def main():
    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备：{device}    缓存：{CACHE}")
    print(f"开始下载 {MODEL}（约 2GB，网速不同几分钟到十几分钟，别关窗口）…")
    model = CrossEncoder(MODEL, cache_folder=CACHE, max_length=512, device=device)
    print("下载/加载完成 ✅ 测两句看看它分得清不：\n")

    # 同一提问 vs 两段正文：一段是错的"破碎"，一段是对的"非破碎"
    q = "波浪的非破碎效应对海洋上层混合有何贡献？"
    pairs = [
        (q, "波浪破碎会把动能转化成湍流，增强海洋上层的混合。"),
        (q, "非破碎的波浪同样能搅动海洋上层，促进湍流混合，是海洋混合的重要机制。"),
    ]
    scores = model.predict(pairs)
    for (_, text), s in zip(pairs, scores):
        print(f"    {s:7.3f}  {text[:26]}…")

    # 存档路径提示（供离线加载用，其实 CrossEncoder 同参直接命中缓存即可）
    import huggingface_hub
    cached = huggingface_hub.try_to_load_from_cache(MODEL, "config.json") if hasattr(huggingface_hub, "try_to_load_from_cache") else None
    if cached:
        print(f"\n模型缓存命中：{cached}")


if __name__ == "__main__":
    main()
