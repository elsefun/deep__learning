# -*- coding: utf-8 -*-
"""D1-c 挖矿：从语料里找「链式多跳」的天然素材。

【为什么不用 D1 那套挖法】
    D1 的 multihop 通道挖的是"语义邻居"（拿 A 的标题去检索，取第 2~6 名）——
    挖出来的是**并列**关系：A 和 B 讲的是一件事的两半，问句里可以**同时点名**，
    所以一次检索（只要排得好）就能同时拿回两条 → 那不是多跳，是多查询。
    → 实测印证：现有 4 道 multihop 题在 rerank 下全过。

【链式长什么样】
    第二次查询用什么词，**必须先把第一次的结果读出来才知道**。
    机器可找的特征（三条同时成立）：
      ① 有个稀有词 T
      ② T 出现在 A 的**正文**里          ← 所以只有"真的读了 A"才知道 T
      ③ T **不在** A 的标题里             ← 所以拿 A 的问题去检索，T 根本进不了查询
      ④ T 出现在 B 的**标题**里          ← 所以知道 T 之后，一步就能查到 B
    → 链条 = 问 A 的主题 → 读出 T → 拿 T 查 → B。
    ★ 单跳做不到的原因很硬：问句里根本没有 T，检索器不可能凭空把它加进查询。

用法：
    ../venv/Scripts/python.exe -X utf8 _mine_chain.py
产物：
    data/_mine_chain.json   （原始候选）
    _mine_chain.txt         （给人读的，就这个要你看）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core import bm25 as bm25_mod
from eval.eval_retrieval import text_similarity

KB_PATH = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_JSON = HERE / "data" / "_mine_chain.json"
OUT_TXT = HERE / "logs" / "_mine_chain.txt"

MAX_DF = 20          # T 最多允许多少条 QA 的正文提到它（越少越"专有"）
MIN_LEN = 3          # ★ 至少 3 个字符 —— 第一版设成 2，挖出来全是 jieba 切的碎片
                     #   （"从长"来自"从长紫菜"、"势以"来自"渗透势以平衡"），
                     #   看着像词，其实是两个词的接缝。2 字的碎片太多，3 字开始才基本是整词。
MAX_TITLE_DF = 3     # ★ T 最多出现在 3 个标题里 —— 多了就没法"拿 T 一步查到 B"。
                     #   第一版是 8，于是 T 常常是"具体措施"这种泛词，能查到几十条。
SIM_LO, SIM_HI = 0.12, 0.60   # ★ A 和 B 的标题相似度必须落在这个中间带。
                     #   < 0.12 = 两条根本不是一个话题（内孤立波 vs 长紫菜），造出来的
                     #            题没人会问；> 0.60 = 本来就是并列题（D1 的老毛病）。
                     #   中间这一段 = 同一领域、不同问题 —— 才是"跳"过去有意义的距离。
SHARE_LO, SHARE_HI = 3, 400   # A、B 标题必须至少共用一个"中频词"（df 落在这个区间）
                     #   → 机器判"这两条讲的是同一个领域"，不靠我嘴说
TOP_N = 150          # 输出多少条候选给人工看


# ★ 第二版残留的坏形状：「正交和」（来自"正交和反交"）、「如牙突」（来自"如牙突、瘤状物"）、
#   「高和活」（来自"壳高和活体重"）—— 全是 jieba 把连词/介词切进了词里。
#   判据：**虚字出现在 T 里，就基本可以断定这是两个词的接缝**（真术语很少自带"和""如""的"）。
#   代价是会误杀「饱和」这类真词 —— 但它们本来也太泛，当不了链条的枢轴，误杀不心疼。
STOP_CHARS = set("和与及的地得在为是以有等如到从对把被则而就都也很更最或并且之其于此")


def _lang_ok(t: str) -> bool:
    """T 的形态检查：中文要 >=3 字、纯拉丁要 >=5 字符、且不含虚字。"""
    if not t or t.isdigit():
        return False
    cjk = sum(1 for ch in t if "一" <= ch <= "鿿")
    if cjk == len(t):                    # 全中文
        return len(t) >= MIN_LEN and not (set(t) & STOP_CHARS)
    if cjk == 0:                         # 全拉丁
        return len(t) >= 5
    return False                         # 中英混的（分词接缝）一律拒


def _same_lang(a: str, b: str) -> bool:
    """两条是不是同一种语言（标题里中文字符占比都过半 / 都不过半）。"""
    def cn_ratio(s):
        return sum(1 for ch in s if "一" <= ch <= "鿿") / max(1, len(s))
    return (cn_ratio(a) > 0.5) == (cn_ratio(b) > 0.5)


def main():
    kb = json.load(io.open(KB_PATH, encoding="utf-8"))
    n = len(kb)
    print(f"语料 {n} 行，开始分词 …")

    titles, answers = [], []
    for r in kb:
        c = r["conversations"]
        titles.append(c[0]["value"].strip())
        answers.append(c[1]["value"].strip())

    title_tokens = [set(bm25_mod.tokenize(t)) for t in titles]
    print("标题分完，正文分词中 …")
    ans_tokens = [set(bm25_mod.tokenize(a)) for a in answers]
    print("分词完，建倒排 …")

    term2ans = defaultdict(list)
    for i, ts in enumerate(ans_tokens):
        for t in ts:
            term2ans[t].append(i)
    term2title = defaultdict(list)
    for i, ts in enumerate(title_tokens):
        for t in ts:
            term2title[t].append(i)

    # ---- 找候选：T 满足 ①②③④ ----
    cands = []
    for t, alist in term2ans.items():
        if not _lang_ok(t) or len(alist) > MAX_DF:
            continue
        blist = term2title.get(t)
        if not blist or len(blist) > MAX_TITLE_DF:
            continue
        for a in alist:
            if t in title_tokens[a]:          # 条件 ③：T 不能在 A 的标题里
                continue
            for b in blist:
                if b == a:
                    continue
                cands.append((t, a, b))

    print(f"形态过滤后候选 {len(cands)} 条。领域/距离过滤 + 打分 …")

    # ---- 打分：T 越稀有越好；A 的标题跟 B 的标题越不重叠越好（两条本来离得远才算"跳"）----
    scored = []
    for t, a, b in cands:
        ta, tb = titles[a], titles[b]
        if not _same_lang(ta, tb):
            continue
        tsim = text_similarity(ta, tb)
        if not (SIM_LO <= tsim <= SIM_HI):    # ★ 中间带：同领域、不同问题
            continue
        # 标题共用一个中频词 → 机器判定"同一个领域"
        shared = [w for w in (title_tokens[a] & title_tokens[b])
                  if SHARE_LO <= len(term2ans.get(w, ())) <= SHARE_HI
                  and _lang_ok(w)]
        if not shared:
            continue
        df = len(term2ans[t])
        s = (1.0 / (df + 1)) * 2.0 + (1.0 - tsim) + 0.05 * len(shared)
        scored.append({"term": t, "df": df, "a": a, "b": b, "shared": shared[:4],
                       "title_sim": round(tsim, 3), "score": round(s, 4)})
    scored.sort(key=lambda x: -x["score"])

    # 每对 (a,b) 只留分最高的那个词
    seen, uniq = set(), []
    for c in scored:
        k = (c["a"], c["b"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)

    OUT_JSON.write_text(json.dumps(uniq, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 出人读版 ----
    lines = []
    lines.append(f"# 链式多跳候选（共 {len(uniq)} 对，取了前 {min(TOP_N, len(uniq))} 对）")
    lines.append("#")
    lines.append("# 读法：关于【A】的问题是入口 —— 查它 → 在 A 的正文里读到那个词 T →")
    lines.append("#       拿 T 去查 → 落到【B】。★ 问句里不会出现 T，所以单跳不可能做到。")
    lines.append("#")
    for i, c in enumerate(uniq[:TOP_N], 1):
        a, b, t = c["a"], c["b"], c["term"]
        av, bv = answers[a], answers[b]
        pos = av.find(t)
        snippet = av[max(0, pos - 45): pos + 55].replace("\n", " ").replace("    ", " ")
        lines.append("")
        lines.append(f"== {i}. T=「{t}」 df={c['df']} 标题相似度={c['title_sim']} "
                     f"共用词={c['shared']} ==")
        lines.append(f"   A 标题 : {titles[a]}")
        lines.append(f"   A 正文里这句 : …{snippet}…")
        lines.append(f"   B 标题 : {titles[b]}")
        lines.append(f"   B 答案开头 : {bv[:100].replace(chr(10), ' ')}")
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT_TXT.name}（{len(uniq)} 对候选）")


if __name__ == "__main__":
    main()
