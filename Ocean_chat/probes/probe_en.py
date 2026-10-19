# -*- coding: utf-8 -*-
"""
D1-b 探针：向量路对英文到底失效到什么程度？（一次性探查，用完不必维护）

为什么这个脚本不连 Milvus
-------------------------
线上第二路召回用的是 `title_vector`，而 title_vector 就是 **title 文本的 bge 向量**，
title 文本本身就躺在 `data/OceanInstruct-v0.2.json` 里。所以我自己拿同一份
`bge-small-zh-v1.5` 把 50,228 条 title 现算一遍，就得到了**一模一样的那个矩阵**，
然后在 numpy 里直接算余弦 —— 好处三条：

  1. **不用关网页**（Milvus-Lite 单进程独占锁，probe_hard.py 就得关）；
  2. **不受召回深度限制**（线上每路只取 30 条，我看排名一路看到 50,228）；
  3. **可复现**：同一条命令、同一份缓存，数字每次一样。

代价：这里量的是**标题向量路**（线上 `q_all` 那一路），不是正文向量路（`content_all`）。
正文那条要另算（答案文本较长），本脚本先不碰 —— 但如果标题路对英文已经死了，
正文路用的是同一个模型、同一批英文文本，结论大概率同向。

跑法（在 Ocean_chat 目录下）
------------------------------
    ../venv/Scripts/python.exe -X utf8 probe_en.py
    ../venv/Scripts/python.exe -X utf8 probe_en.py rebuild   # 强制重算标题向量缓存

首次会算 5 万条 title 的向量并缓存到 `data/_title_vec.npz`（约 1~3 分钟，之后秒开）。
详细报告写 `data/_probe_en.txt`（utf-8）；控制台只打 ASCII 摘要（GBK 不打中文）。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线：绝不联网 HuggingFace
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"
CACHE = HERE / "data" / "_title_vec.npz"
REPORT = HERE / "data" / "_probe_en.txt"
HF_CACHE = HERE / "huggingface_cache"

CJK = re.compile(r"[一-鿿]")
LAT = re.compile(r"[A-Za-z]")

_MODEL = None


def is_en(s: str) -> bool:
    """这条文本是英文的吗？判据：有拉丁字母、且**一个汉字都没有**。

    为什么不用 langdetect 之类：这语料里没有"中英混排"的答案（要么全中要么全英），
    一个正则足够，还省一个依赖。混排的边界情况宁可判成中文（有汉字就是中文）。
    """
    return bool(LAT.search(s)) and not CJK.search(s)


def load_model():
    """只加载一次 bge —— 跟 OREantest.load_embedding 同一个模型、同一个缓存目录。

    编码参数也跟 OREantest.get_embedding 一致（normalize_embeddings=True、不加指令前缀），
    这样算出来的向量跟库里存的那份才是**同一个东西**。
    """
    global _MODEL
    if _MODEL is None:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[model] 加载 bge-small-zh-v1.5（{dev}）")
        _MODEL = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=dev,
                                     cache_folder=str(HF_CACHE))
    return _MODEL


def load_kb():
    return json.load(open(KB_JSON, encoding="utf-8"))


def load_titles(kb):
    return [e["conversations"][0]["value"].strip() for e in kb]


def embed_titles(titles, rebuild=False):
    """5 万条 title → (50228, 512) 归一化向量。落盘缓存，重复跑不重算。

    ★ 缓存文件带 `_` 前缀，跟正式产物（vector_bank_v2.npz）区分开 ——
      这是探查脚本的临时缓存，别让人误以为它是索引的一部分。
    """
    if CACHE.exists() and not rebuild:
        T = np.load(CACHE)["T"]
        if T.shape[0] == len(titles):
            print(f"[cache] 复用 {CACHE.name}  {T.shape}")
            return T
        print(f"[cache] 条数对不上（{T.shape[0]} vs {len(titles)}），重算")
    t0 = time.time()
    print(f"[embed] 正在算 {len(titles)} 条 title 向量… 首次约 1~3 分钟")
    T = load_model().encode(titles, normalize_embeddings=True, batch_size=128,
                            show_progress_bar=True)
    T = np.asarray(T, dtype=np.float32)
    np.savez_compressed(CACHE, T=T)
    print(f"[embed] 完成 {T.shape}  用了 {time.time()-t0:.0f}s → {CACHE.name}")
    return T


def enc_one(text):
    return np.asarray(load_model().encode(text, normalize_embeddings=True),
                      dtype=np.float32)


def topk_lang_mix(T, langs_en, qi, k=10):
    """以第 qi 条为查询，看前 k 名里英文条目占几个（**把自己排除掉**）。

    排除自己很关键：不排除的话每条查询的第 1 名永远是它自己，
    语言占比就被自己的语言白送一分，看不出跨语言能力。
    """
    sims = T @ T[qi]
    sims[qi] = -2.0                     # 屏蔽自己
    idx = np.argpartition(-sims, k)[:k]
    return sum(1 for j in idx if langs_en[j])


def ranks_of(T, q, target_idxs):
    """查询向量 q 在全部 title 里的余弦排名（1 基），逐个 gold 返回。

    这里看的是**标题路找不找得到**；"拿没拿全"的问题留给 eval_retrieval.py 的 all@k。
    """
    sims = T @ q
    order = np.argsort(-sims)
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(1, len(order) + 1)
    return [int(pos[int(i)]) for i in target_idxs]


def run_length(langs_en):
    """把语言序列压成 (值, 长度) 段 —— 看语料是不是按「话题块」组织的。"""
    out, cur, cnt = [], langs_en[0], 0
    for v in langs_en:
        if v == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur, cnt = v, 1
    out.append((cur, cnt))
    return out


def stat_line(name, ranks):
    """一组名次 → 一行统计。名次是"第几名找到"，越小越好。"""
    a = np.array(ranks)
    if len(a) == 0:
        return f"  {name:<26} n=0"
    return (f"  {name:<26} n={len(a):<4} 排名中位数={int(np.median(a)):<7}"
            f" hit@1={np.mean(a<=1):.0%}  hit@8={np.mean(a<=8):.0%}  "
            f"hit@30={np.mean(a<=30):.0%}")


def main():
    rebuild = "rebuild" in sys.argv
    kb = load_kb()
    titles = load_titles(kb)
    n = len(titles)
    langs_en = [is_en(t) for t in titles]
    T = embed_titles(titles, rebuild)

    w = open(REPORT, "w", encoding="utf-8")

    def W(s=""):
        w.write(s + "\n")
        print(s.encode("ascii", "replace").decode("ascii"))

    W("=" * 74)
    W("D1-b 探针报告：向量路的语言问题")
    W(f"语料 {n} 条；title 向量由 bge-small-zh-v1.5 现算（跟线上同一模型、同一文本）")
    W("=" * 74)

    # ---------- 1. 语料是什么语言组成的 ----------
    n_en = sum(langs_en)
    W("\n【1】语料的语言组成")
    W(f"  英文条目 {n_en}（{n_en/n:.1%}）／中文条目 {n-n_en}（{(n-n_en)/n:.1%}）")
    runs = run_length(langs_en)
    sizes = [l for _, l in runs]
    W(f"  语言序列被切成 {len(runs)} 段；段长 中位数={int(np.median(sizes))} "
      f"最小={min(sizes)} 最大={max(sizes)}")
    W(f"  前 80 条：{''.join('E' if v else 'C' for v in langs_en[:80])}")
    W("  ↑ 不是随机交错，是【中文一小块 + 英文一小块】交替 → 语料按话题块组织")

    # ---------- 2. 平行对：同一道题是不是中英各存了一份 ----------
    W("\n【2】中英平行对检测：每条英文条 × 它最像的那条中文条（按 title 余弦）")
    en_idx = [i for i in range(n) if langs_en[i]]
    zh_idx = np.array([i for i in range(n) if not langs_en[i]])
    rng = np.random.default_rng(0)
    samp = rng.choice(en_idx, size=min(600, len(en_idx)), replace=False)
    best = T[zh_idx] @ T[samp].T                 # (n_zh, n_samp)
    top, mx = best.argmax(axis=0), best.max(axis=0)
    W(f"  抽样 {len(samp)} 条英文条目，各自找最像的中文条目：")
    for thr in (0.95, 0.90, 0.85, 0.80, 0.70):
        W(f"    余弦 >= {thr:.2f} 的占 {np.mean(mx >= thr):.1%}")
    W(f"    中位余弦 = {np.median(mx):.3f}   均值 = {mx.mean():.3f}")
    rnd = zh_idx[rng.choice(len(zh_idx), size=len(samp), replace=False)]
    base = np.einsum("ij,ij->i", T[samp], T[rnd])   # 对照组：配一条随机中文条
    W(f"  对照组（英文条 × 随机中文条）：中位余弦 = {np.median(base):.3f}   "
      f"均值 = {base.mean():.3f}")
    W("  ── 两者差得越远，「英文条真的有中文孪生」越成立 ──")
    W("  最像的 6 对样例：")
    for k in np.argsort(-mx)[:6]:
        e, z = int(samp[k]), int(zh_idx[top[k]])
        W(f"    cos={mx[k]:.3f}")
        W(f"      EN[{e:>6}] {titles[e][:96]}")
        W(f"      ZH[{z:>6}] {titles[z][:96]}")

    # ---------- 3. 跨语言检索还活着吗 ----------
    W("\n【3】跨语言检索：中文提问，前 10 名里有几个英文条目？（反之亦然）")
    W("     已屏蔽查询自己；随机 300 条 × top-10")
    for name, pool in (("中文提问", [i for i in range(n) if not langs_en[i]]),
                       ("英文提问", en_idx)):
        qs = rng.choice(pool, size=min(300, len(pool)), replace=False)
        mix = [topk_lang_mix(T, langs_en, int(q), 10) for q in qs]
        W(f"  {name}：前 10 名里英文条目数  均值 = {np.mean(mix):.2f} / 10")
    W("  （中文提问期望 0；英文提问期望 ~10；中间值 = 两语言在同一空间里混着）")
    W("  ★ 平行对的尖锐版本：拿英文条做查询，**它自己的中文孪生**排第几？")
    tw = []
    for k in range(len(samp)):
        e, z = int(samp[k]), int(zh_idx[top[k]])
        if mx[k] >= 0.85:
            tw.append(ranks_of(T, T[e], [z])[0])
    if tw:
        W(stat_line("英文条→中文孪生", tw))
        W(f"    （这 {len(tw)} 对是余弦>=0.85 的；孪生排在几千名 = 跨语言检索已死）")

    # ---------- 4. 已有标注题的 gold 全库排名 ----------
    W("\n【4】已有标注题：gold 在全部 title 里排第几（按「提问语言×gold语言」分组）")
    W("     量的是**标题向量路**（线上 q_all），不是正文路（content_all）")
    buckets = {}
    per_q = []
    # 先把所有 gold idx 收齐，一次算出「每条 title × 每个 gold」的余弦（50k×20，很小）
    all_gold = []
    raw_rows = []
    for tag, fn in (("旧25题", "eval_set.jsonl"), ("难题集", "eval_set_hard.jsonl")):
        for l in open(HERE / fn, encoding="utf-8"):
            if l.strip():
                row = json.loads(l)
                raw_rows.append((tag, row))
                all_gold.extend(row.get("idxs") or [row["idx"]])
    all_gold = sorted(set(all_gold))
    col_of = {i: c for c, i in enumerate(all_gold)}
    sim_to_gold = T @ T[all_gold].T          # (50228, n_gold)
    twin_of = {}
    for i in all_gold:
        other = np.array([j for j in range(n) if langs_en[j] != langs_en[i]])
        col = sim_to_gold[:, col_of[i]]
        j = int(other[np.argmax(col[other])])    # 另一种语言里最像的那条
        twin_of[i] = (j, float(col[j]))

    for tag, row in raw_rows:
        idxs = row.get("idxs") or [row["idx"]]
        q, q_en = row["question"], is_en(row["question"])
        qv = enc_one(q)                          # ★ 每题只编码一次
        targets = list(idxs) + [twin_of[i][0] for i in idxs]
        rk_all = ranks_of(T, qv, targets)
        rk, rk_tw = rk_all[:len(idxs)], rk_all[len(idxs):]
        for i, r in zip(idxs, rk):
            buckets.setdefault((q_en, langs_en[i]), []).append(r)
        per_q.append((tag, q_en, min(rk), rk, idxs, q, rk_tw))
    W("")
    names = {(False, False): "中文提问 → 中文 gold", (True, True): "英文提问 → 英文 gold",
             (False, True): "中文提问 → 英文 gold", (True, False): "英文提问 → 中文 gold"}
    for key in ((False, False), (True, True), (False, True), (True, False)):
        if key in buckets:
            W(stat_line(names[key], buckets[key]))

    # ---- 4b. ★ 关键：每个 gold 的「另一种语言孪生」被召回了吗 ----
    # 如果 gold 本身排 5000 名、而它的孪生排第 3 名，那"没命中"就是**尺子误判** ——
    # 系统答对了（另一个语言版本内容等价），只是评测只认那一个 idx。
    W("\n【4b】★ 每个 gold 的跨语言孪生（判断「没命中」是真失败还是尺子误判）")
    for tag, q_en, best, rk, idxs, q, rk_tw in per_q:
        W(f"    [{tag}][{'EN提问' if q_en else 'ZH提问'}] {q[:52]}")
        for i, r, rt in zip(idxs, rk, rk_tw):
            j, c = twin_of[i]
            if r > 8 and rt <= 8:
                mark = "  ← ★ 孪生进了前8：尺子误判"
            elif r > 8 and c >= 0.85:
                mark = "  ← 孪生很像但也没进前8：两边都丢"
            elif r > 8:
                mark = "  ← 真失败（孪生也不像）"
            else:
                mark = ""
            W(f"        gold[{i:>6}] {'EN' if langs_en[i] else 'ZH'} rank={r:<7}"
              f"| 孪生[{j:>6}] {'EN' if langs_en[j] else 'ZH'} 相似={c:.3f} rank={rt:<7}{mark}")
    W("\n  读法：gold 没进前 8、但孪生进了前 8 → 系统召回了**内容等价的另一语言版本**，")
    W("        这是**评测的假阴性**（锚错了 idx），不是检索真失败 —— 得改题，不是改代码。")
    W("        孪生也没进前 8 → 真失败，回【3】看是不是整条语言线的问题。")

    W("\n" + "=" * 74)
    W("怎么读这份报告：")
    W("  · 【1】说明语料一半是英文 —— 这条以前没人量过")
    W("  · 【2】若「>=0.90 占比」很高 → 同一道题中英各存了一份，50k 里有大量重复知识")
    W("  · 【3】中文提问的前 10 里英文条目数若≈0 → 中文提问**结构上**召不回英文资料")
    W("  · 【4】按语言分组看中位排名：差在哪个格子，问题就出在哪一格")
    W("=" * 74)
    w.close()
    print(f"\n[done] 详细报告 → {REPORT}")


if __name__ == "__main__":
    main()
