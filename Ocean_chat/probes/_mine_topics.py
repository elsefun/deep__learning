# -*- coding: utf-8 -*-
"""给 `list_topics` 工具挖主题：把标题聚成几十个主题，供人工命名后落盘。

【★ 第一版是怎么死的（别重复踩）】
    第一版：把 50,113 个 title 一起嵌、一起聚（K=40）。
    结果 40 个簇里 **18 个是纯英文、22 个是纯中文** —— 也就是说它先按**语言**劈了一刀。
    更糟的是英文那 5 个最大的簇（2644/2148/1921/1772/1631）是**杂烩**：
    簇1 里同时有「温跃层深度」「印度洋海气」「经向海盆尺度」「水声通信」「深水沉积波」。
    单独拿英文聚 K=25 还是一样（簇内平均余弦 0.712 —— 高得可疑，
    那是"所有英文句子看起来都差不多"的典型信号）。
    ⇒ **根因：`bge-small-zh-v1.5` 对英文没分辨力**（跟 D1-b 查明的英文检索失败同一个根因）。
      它在按 "How does ... influence ..." 这个**句式模板**聚，不是在按内容聚。

【★ 第二版的破法：库是平行的，英文根本不用聚】
    实测发现语料是**中英对照**的：idx0「台风对海滩前滨地形的主要影响是什么？」
    挨着 idx9「What are the main impacts of typhoons on the foreshore topography…」，
    逐字对照。全库按语言切成 2,499 个交替段（每段 8~12 条），
    中文 24,963 条 / 英文 25,130 条 —— 几乎正好一半一半。
    ⇒ 既然英文主题空间跟中文**是同一套**，那就：
      ① 只在**中文**上聚类（bge 中文很准，第一版里 22 个中文簇个个干净）
      ② 英文题**不聚**，按块位置**挂**到它对应的中文题上，跟着中医题一起进簇
      ③ 于是每簇天然带两份（中英），篇数 = 两条都算，主题名只需要中文一个
    ★ 这个挂靠同时是**自检**：如果对得歪，每簇的英文代表就会跑题（变成杂烩）。
      所以产物里中英代表**并排打印**，我要并排读一眼才算数。

【为什么嵌入不加 bge 的检索指令】
    官方说明：做**检索**时 query 要加"为这个句子生成表示以用于检索相关文章："，
    做**聚类/相似度**时不要加 —— 加了会把整个空间往"查询-文档"那个子空间推。

【为什么缓存向量】
    嵌入是最贵的一步，聚类最便宜。缓存下来改 K 只要几秒，不然调一次 K 等一次嵌入。

用法（本脚本只读 json，不碰 Milvus）：
    ../venv/Scripts/python.exe -X utf8 _mine_topics.py            # 默认 K=30
    ../venv/Scripts/python.exe -X utf8 _mine_topics.py 40
    ../venv/Scripts/python.exe -X utf8 _mine_topics.py 30 --reembed
产物：
    data/_title_emb.npy      向量缓存（50228 × 512 float32，约 100MB）
    data/_topics_raw.json    每簇：n_cn / n_en / 中英代表各若干
    _topics_raw.txt          给人读的（我拿它人工命名）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"
EMB_NPY = HERE / "data" / "_title_emb.npy"
OUT_JSON = HERE / "data" / "_topics_raw.json"
OUT_TXT = HERE / "logs" / "_topics_raw.txt"

K_DEFAULT = 30        # ★ 只在中文上聚，中文 24,963 条 → K=30 平均每簇 830 条
REPS = 10             # 每簇取几条中文代表
REPS_EN = 4           # 再并排打几条英文代表（用来自检挂靠对不对）
EMB_BATCH = 256       # 4GB 显存上，短文本 + 512 维，256 一批很稳


def cjk_ratio(s):
    if not s:
        return 0.0
    return sum(1 for ch in s if "一" <= ch <= "鿿") / len(s)


def load_titles():
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))
    titles = [r["conversations"][0]["value"].strip().replace("\n", " ") for r in kb]
    seen, keep = set(), []
    for i, t in enumerate(titles):
        if t in seen:
            continue
        seen.add(t)
        keep.append(i)
    print(f"题面 {len(titles)} 条 → 按 title 去重 {len(keep)} 条")
    return [titles[i] for i in keep]


def embed(titles, reembed=False):
    if EMB_NPY.exists() and not reembed:
        emb = np.load(EMB_NPY)
        if emb.shape[0] == len(titles):
            print(f"向量缓存命中：{EMB_NPY.name} {emb.shape}")
            return emb
        print(f"缓存形状对不上（{emb.shape[0]} vs {len(titles)}），重算")

    from ingest.OREantest import load_embedding
    import torch

    model = load_embedding()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"嵌入 {len(titles)} 条 title（{dev}）…", flush=True)
    t0 = time.time()
    # ★ 不传 max_length：这版 SentenceTransformer 的 encode() 不收它（实测报
    #   "does not accept any additional keyword arguments"）。bge 自己按
    #   max_seq_length 截断，而 title 均值才 15 字，够不着。
    emb = model.encode(titles, batch_size=EMB_BATCH, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    np.save(EMB_NPY, emb)
    print(f"  用时 {time.time() - t0:.0f}s → {EMB_NPY.name} {emb.shape}")
    return emb


def label_langs(titles):
    """给每条打 cn / en / mix。"""
    out = []
    for t in titles:
        r = cjk_ratio(t)
        out.append("cn" if r > 0.5 else ("en" if r < 0.05 else "mix"))
    return out


def align_pairs(labels):
    """★ 平行语料的挂靠：第 i 个中文段 ↔ 第 i 个英文段，段内按相对位置一一对应。

    返回 {中文下标: 英文下标}。对不上的（段长不等、混合条目）就是没有挂靠 ——
    **宁可漏挂也不乱挂**，宁可让英文题不进主题表，也不能把它挂到不对的中文题上。
    """
    runs, cur, start = [], labels[0], 0
    for i, x in enumerate(labels[1:], 1):
        if x != cur:
            runs.append((cur, start, i))
            cur, start = x, i
    runs.append((cur, start, len(labels)))

    cn_runs = [r for r in runs if r[0] == "cn"]
    en_runs = [r for r in runs if r[0] == "en"]
    print(f"段：{len(runs)} 个（中文段 {len(cn_runs)} / 英文段 {len(en_runs)}）")

    pairs = {}
    for (_, ca, cb), (_, ea, eb) in zip(cn_runs, en_runs):
        n = min(cb - ca, eb - ea)
        for t in range(n):
            pairs[ca + t] = ea + t
    print(f"按块位置挂靠上 {len(pairs)} 对（中文 {sum(1 for l in labels if l=='cn')} 条）")
    return pairs


def main(k=K_DEFAULT, reembed=False):
    from sklearn.cluster import MiniBatchKMeans

    titles = load_titles()
    labels = label_langs(titles)
    n_cn = sum(1 for l in labels if l == "cn")
    n_en = sum(1 for l in labels if l == "en")
    n_mix = sum(1 for l in labels if l == "mix")
    print(f"中文 {n_cn} / 英文 {n_en} / 混合 {n_mix}")

    pairs = align_pairs(labels)

    emb_all = embed(titles, reembed)
    cn_idx = np.array([i for i, l in enumerate(labels) if l == "cn"])
    # ★ 英文题不参与聚类，只按挂靠跟着走（理由见文件头）
    E = emb_all[cn_idx]

    print(f"MiniBatchKMeans 只在中文上聚，K={k}，{E.shape} …", flush=True)
    t0 = time.time()
    km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=10, batch_size=2048)
    lab = km.fit_predict(E)
    print(f"  用时 {time.time() - t0:.0f}s")

    # 中文题 → 它挂着的英文题
    mate = {}                                  # 中文全局下标 -> 英文全局下标
    for c, e in pairs.items():
        mate[c] = e

    sims = (E * km.cluster_centers_[lab]).sum(axis=1)      # 已归一化 → 点积 = 余弦
    clusters = []
    for c in range(k):
        sel = np.where(lab == c)[0]
        if not len(sel):
            clusters.append({"c": c, "n_cn": 0, "n_en": 0, "reps": [], "reps_en": []})
            continue
        top = sel[np.argsort(-sims[sel])][:REPS]
        rep_cn = [titles[cn_idx[i]] for i in top]
        # 英文代表：只从**真的挂靠上**的中文题里取，按同样的离质心远近排
        rep_en = []
        for i in top:
            g = cn_idx[i]
            if g in mate:
                rep_en.append(titles[mate[g]])
            if len(rep_en) >= REPS_EN:
                break
        n_en_c = sum(1 for g in (cn_idx[i] for i in sel) if g in mate)
        clusters.append({"c": c, "n_cn": int(len(sel)), "n_en": int(n_en_c),
                         "cjk": round(float(np.mean([cjk_ratio(titles[cn_idx[i]]) for i in sel])), 3),
                         "reps": rep_cn, "reps_en": rep_en})
    clusters.sort(key=lambda x: -x["n_cn"])

    sizes = [c["n_cn"] for c in clusters]
    print(f"\n簇大小（中文侧）：最大 {max(sizes)}  最小 {min(sizes)}  中位 {int(np.median(sizes))}")
    print(f"  超大的（>3 倍中位）：{sum(1 for s in sizes if s > 3 * np.median(sizes))} 个"
          f"   极小的（< 200）：{sum(1 for s in sizes if s < 200)} 个")
    cov = sum(c["n_en"] for c in clusters)
    print(f"  英文挂靠覆盖：{cov}/{n_en} = {cov / n_en:.0%}")

    OUT_JSON.write_text(json.dumps(clusters, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [f"# 主题聚类：只在中文上聚 K={k}（中 {n_cn} / 英 {n_en} 条，英文按平行结构挂靠）", ""]
    for rank, c in enumerate(clusters, 1):
        lines.append(f"===== 簇{rank:>2}  中文 {c['n_cn']} 条 / 挂靠到的英文 {c['n_en']} 条 =====")
        for t in c["reps"]:
            lines.append(f"   中 | {t[:76]}")
        for t in c["reps_en"]:
            lines.append(f"   英 | {t[:76]}")
        lines.append("")
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT_JSON.name} / {OUT_TXT.name}")


if __name__ == "__main__":
    kk, re = K_DEFAULT, "--reembed" in sys.argv
    for a in sys.argv[1:]:
        if a.isdigit():
            kk = int(a)
    main(kk, re)
