# -*- coding: utf-8 -*-
"""E3 记忆召回的标定尺子（**离线**，只加载本地 bge，几秒钟跑完）。

  ../venv/Scripts/python.exe -X utf8 eval_recall.py

★ 这个脚本存在的**唯一**目的：定出 RECALL_MIN_SCORE 那个数，并且留下"凭什么这么定"。
  召回是无条件跑的 + 靠分数把门（见 main_web.memory_context 上面那段），
  所以整个 E3 的成败就压在这个阈值上：定低了乱塞记忆、定高了等于没做。

★ 为什么不并进 eval_memory.py（那条线是 E2 的抽取尺子）：
  那边要联网、要花 API 钱、跑一次几十秒 —— "要花钱"和"随时能跑"混在一起，
  结果就是每次想量个阈值都嫌贵。量召回只用本地 bge，跟钱无关，所以另起一个文件。

★ 为什么要 ast 抠 load_embedding / get_batch_embedding，不 import OREantest：
  那个 import 会连带拖进 langchain / tiktoken / Milvus，几秒起步 + 背单进程锁 ——
  而这把尺子只用到两个函数。跟 eval_memory.py / test_*.py 是同一个做法。
  （顺带一个好处：这样它就能在**网页开着**的时候照样跑。）

⚠️ 临时 MemoryStore 落在 tempfile 目录里 —— **不碰** logs/memory.jsonl。
   这把尺子是"量"，不是"写"。

────────────────────────────────────────────────────────────────────────────
2026-10-13 第一次标定的结论（**先说结果，省得每次重跑都重新震惊一遍**）
    正样本里 top1 最低的有效样本：0.448（「我想在本地部署个模型，有什么建议」）
    负样本里 top1 最高的一个：    0.788（「海洋遥感是什么」 ← 记忆「用户是做海洋遥感方向的」）
  ⇒ **没有哪条阈值能把两组分开**，而且不是差一点：是 0.788 > 0.448 这种倒挂。
     原因不是阈值定得不好，是**语义相似度天然分不出这两件事** ——
     「他在问这个领域」和「他的事实是这个领域」在向量空间里就是同一件事。
     要分开得上真模型（让 LLM 判一句"这条记忆跟这个问题有关吗"），那是另一个量级的成本。
  ⇒ 所以这一版不是"找分界点"，而是**选愿意付的代价**（下面那张表就是代价表），
     取 RECALL_MIN_SCORE = 0.50：12 组正样本命中 10，8 组负样本误召回 1（就是那一条）。
     取舍理由（★ 跟路线图那句「误召回比漏召回更糟」是**反的**，所以写清楚）：
       ① 误召回的那一条**是真的**（用户确实做海洋遥感）—— 路线图那句话怕的是**错**记忆，
          错记忆会污染每一次回答；真记忆只是"多说一句不相关的话"。
       ② prompt 里有第二道闸：「与本次问题无关就直接无视」（见 _memory_block）——
          这一版的判断是"用一句话的提示词换掉一半的召回率，值"。
       ③ 抬高阈值的代价是**这条功能等于没做**：0.80 时只剩 2 组正样本能过。
  ⚠️ 这几个数**以 `memory_store.RECALL_MIN_SCORE` 上面那段注释为准** ——
     这份文件头曾被写错过一次（0.532 / 9 条），跑一遍 `eval_recall.py` 就能当场对出来。
────────────────────────────────────────────────────────────────────────────
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import ast
import os
import sys
import tempfile
from pathlib import Path

# ★ 必须在 import transformers / sentence_transformers **之前**设好（它们读这个变量是
#   在 import 的瞬间），所以这两行只能待在 import 前面。
#   ★ 为什么要设：实测这台机器连 huggingface.co **会超时**，于是加载模型时 transformers 会对
#     adapter_config.json / processor_config.json 一个一个发 HEAD 探测、每个重试 5 次 ——
#     光加载就卡好几分钟，尺子直接没法用。模型在 F 盘缓存里是**完整**的，所以直接告诉它
#     "别联网，用缓存"。（顺带：这台机器上服务启动慢多半也是这个原因。）
#   ★ 副作用说清楚：万一缓存被清了，这里会**立刻报错**（而不是卡几分钟再报错）——
#     那是想要的失败方式。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from sentence_transformers import SentenceTransformer        # noqa: E402

BASE = Path(__file__).resolve().parent.parent
fails = []


def _safe(t):
    return str(t).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


_print = print


def print(*a, **kw):
    """过一道 GBK —— 中文 Windows 控制台打不出 emoji，直接 print 会把"测试失败"变成"测试崩了"。
    （跟其他几把尺子同款；注意 ★ 能打、⚠️/✓ 打不出来，所以正文里一律用 ASCII 或中文。）"""
    _print(*[_safe(x) for x in a], **kw)


# ---------------------------------------------------------------- 抠编码器
def _extract(path, want, ns):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in want:
            nodes.append(n)
        elif isinstance(n, ast.Assign):
            names = [t.id for t in n.targets if isinstance(t, ast.Name)]
            if names and names[0] in want:
                nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


import torch                                                  # noqa: E402  (device 那行要用)

_eng = _extract(BASE / "ingest" / "OREantest.py",
                {"device", "load_embedding", "get_batch_embedding"},
                {"torch": torch, "SentenceTransformer": SentenceTransformer, "Path": Path})
get_batch_embedding = _eng["get_batch_embedding"]

from core import memory_store  # noqa: E402
from core.memory_store import MemoryStore                          # noqa: E402

print("加载 bge（跟网页用的是同一个模型，从 F 盘的缓存读，不联网）…")
my_embedding = _eng["load_embedding"]()


def encode(texts):
    """跟 main_web._mem_encode 逐字同款 —— 尺子量的必须是**线上那一条路**，
    不能自己另写一个编码方式（那量出来的数对不上线上，等于没量）。"""
    return get_batch_embedding(list(texts), my_embedding)


# ============================================================
#  ① 真记忆：memory.jsonl 里现有的那 4 条（迁移到 owner 之后就是这 4 条）
# ============================================================
MEMORIES = [
    ("用户是做海洋遥感方向的", "fact"),
    ("用户正在写毕业论文", "goal"),
    ("用户的电脑只有 4GB 显存", "constraint"),
    ("用户即将毕业，正在找工作", "fact"),
]

# ============================================================
#  ② 人工标准答案：20 组
#     want = 命中了哪几条算对（按上面 MEMORIES 的下标）；
#     [] = **一条都不该召回**（负样本）。
#  ★ 负样本里必须有「海洋遥感是什么」这一类：记忆里带**知识库的领域词**，相似度天然偏高，
#    是误召回风险最高的一类 —— 这一版不专门测它，等于没测阈值。
#  （实测：它就是那个躲不开的 0.788。留着它当负样本，是为了让"这条一直在误召回"**一直可见**，
#    而不是把它偷偷划成正样本让报表好看。）
# ============================================================
CASES = [
    # ---- 12 组正样本：该召回哪条 ----
    ("我这台电脑能跑多大的本地模型？",          [2]),
    ("推荐个适合我的显卡的模型",                [2]),
    ("4GB 显存够用吗",                          [2]),
    ("我想在本地部署个模型，有什么建议",        [2]),      # ★ 已知会漏，见下面"已知的缺口"
    ("我毕业论文还没写完，怎么办",              [1]),
    ("写论文卡住了，越写越烦",                  [1]),
    ("毕业论文答辩要注意什么",                  [1]),
    ("我快毕业了，找工作好焦虑",                [3]),
    ("简历怎么写才好",                          [3]),
    ("我做海洋遥感这个方向，就业前景怎么样",    [0, 3]),
    # 这一组两种都算对（"研究方向"和"正在写毕业论文"都切题）——
    # ★ 标准答案**本身有歧义**时，别硬写成"只能是一种"：那样量出来的是我的偏好，不是系统的好坏。
    ("我的研究方向有什么发展空间",              [0, 1]),
    ("遥感方向读研值不值",                      [0]),
    # ---- 8 组负样本：一条都不该召回 ----
    ("温跃层是什么",                            []),
    ("海洋遥感是什么",                          []),      # ★ 关键：领域词撞车，两条阈值都分不开
    ("厄尔尼诺对海洋气候有什么影响？",          []),
    ("十月份为什么鱼塘容易死鱼",                []),
    ("Kafka 的缓冲作用是什么",                  []),
    ("grep 是什么",                             []),
    ("介绍一下 Flink 和 Iceberg",               []),
    ("你好",                                    []),
]

DEFAULT_MIN = memory_store.RECALL_MIN_SCORE        # ★ 只读这一个数，不在尺子里另写一份
TOPN = memory_store.RECALL_TOP_N


def build_store():
    """建一个临时 store，装进那 4 条真记忆。返回 (store, [4 个 id])。"""
    tmp = Path(tempfile.mkdtemp(prefix="eval_recall_"))
    st = MemoryStore(path=tmp / "memory.jsonl")
    ids = [st.append("owner", text, kind, source_turn="eval_recall") for text, kind in MEMORIES]
    return st, ids


def score_all(st, idx_of):
    """**零阈值**给 20 组各打一次分（要看到分数本身，不能被阈值砍掉）。

    返回 [{"q", "want", "scores": [(下标, 分数), ...] 降序}]
    ★ 只编码一次，后面选阈值的代价表全在这份结果上算 —— 不重复调模型。
    """
    rows = []
    for q, want in CASES:
        hits = st.recall("owner", q, encode=encode, top_n=len(MEMORIES), min_score=0.0)
        rows.append({"q": q, "want": want,
                     "scores": [(idx_of[h["id"]], h["score"]) for h in hits]})
    return rows


def at_threshold(rows, t):
    """在阈值 t 下的四类结果（**纯算**，不碰模型）。"""
    pos_hit, pos_miss, neg_ok, neg_bad = [], [], [], []
    for r in rows:
        got = [i for i, s in r["scores"] if s >= t][:TOPN]      # 跟线上一样：截 top_n
        if r["want"]:
            (pos_hit if (got and got[0] in r["want"]) else pos_miss).append((r["q"], got))
        else:
            (neg_ok if not got else neg_bad).append((r["q"], got))
    return pos_hit, pos_miss, neg_ok, neg_bad


def main():
    st, ids = build_store()
    idx_of = {mid: i for i, mid in enumerate(ids)}
    rows = score_all(st, idx_of)

    print()
    print("=" * 78)
    print("  逐组看  分数[记忆下标]，从高到低全列出来")
    print("  光看 top1 分不出『有一条真的像』和『四条全都差不多（= 压根没信号）』，")
    print("  这两种要区别对待 —— 前者是信号，后者是噪声，阈值对它们的作用完全不同。")
    print("=" * 78)
    for r in rows:
        kind = "正" if r["want"] else "负"
        top_i, top_s = r["scores"][0]
        mark = "对" if top_i in r["want"] else "错"
        span = "  ".join(f"{s:.3f}[{i}]" for i, s in r["scores"])
        print(f"  {kind} {r['q'][:24]:26s} {mark}  {span}")

    # ============================================================
    #  ③ 那个数 —— 这个脚本存在的意义
    # ============================================================
    lo = min(r["scores"][0][1] for r in rows if r["want"])
    hi = max(r["scores"][0][1] for r in rows if not r["want"])
    print()
    print("=" * 78)
    print("  标定")
    print("=" * 78)
    print(f"  正样本里 top1 最低的一条：{lo:.3f}   （「{min((r for r in rows if r['want']), key=lambda r: r['scores'][0][1])['q']}」）")
    print(f"  负样本里 top1 最高的一条：{hi:.3f}   （「{max((r for r in rows if not r['want']), key=lambda r: r['scores'][0][1])['q']}」）")
    print()
    print("  ！尺度提醒：bge-small-zh 上**不相关的两句中文**常年也在 0.3~0.5，")
    print("     所以『0.5 看着挺高』是错觉。别为了好看把阈值凑成整数。")
    print()

    if lo > hi:
        rec = round((lo + hi) / 2, 2)
        print(f"  → 分得开（正样本最低 {lo:.3f} > 负样本最高 {hi:.3f}）。")
        print(f"    阈值取两者中点：{rec:.2f}")
    else:
        # ★ 分不开时**不许**假装有中间点。改成把"代价"摊开：
        #   每一条候选阈值 -> 漏掉几组正样本 / 放进几组负样本。
        print(f"  X **没有哪条阈值能把两组分开**：正样本最低 {lo:.3f} <= 负样本最高 {hi:.3f}。")
        print("    这不是阈值没定好，是**语义相似度天然分不出这两件事** ——")
        print("    「他在问这个领域」和「他的事实是这个领域」在向量空间里就是同一件事。")
        print()
        print("    所以下面不是『找分界点』，而是**选愿意付的代价**：")
        print()
        print("      阈值   正样本命中   负样本误召回   合计")
        best, best_score = None, None
        for t in [round(0.30 + 0.05 * i, 2) for i in range(11)]:
            ph, pm, no, nb = at_threshold(rows, t)
            total = len(ph) + len(no)
            # 挑"合计最高；同分取误召回更少的那条"（宁可漏，跟路线图原话一致）
            if best_score is None or (total, -len(nb)) > best_score:
                best, best_score = t, (total, -len(nb))
            print(f"      {t:.2f}   {len(ph):2d}/{len(ph) + len(pm)}"
                  f"       {len(nb):2d}/{len(nb) + len(no)}          {total}")
        print()
        print(f"    → 合计最高的那条是 {best:.2f}（{best_score[0]}/20）")
        rec = best

    # ============================================================
    #  ④ 按这个阈值真跑一遍（走 recall 本体，不是上面那份算出来的）
    # ============================================================
    print()
    print("=" * 78)
    print(f"  按阈值 {rec:.2f} 复跑 20 组（真调 recall，连阈值那道判断一起验）")
    print("=" * 78)
    n_ok, misses, false_hits = 0, [], []
    for q, want in CASES:
        hits = st.recall("owner", q, encode=encode, min_score=rec)
        got = [idx_of[h["id"]] for h in hits]
        ok = (got and got[0] in want) if want else (not got)
        n_ok += 1 if ok else 0
        if not ok:
            (misses if want else false_hits).append((q, want, got))
        print(f"  [{'OK' if ok else 'FAIL'}] {q[:28]:30s} 期望 {want if want else '[]'}"
              f"  实际 {got if got else '[]'}")

    print()
    print(f"  通过 {n_ok}/{len(CASES)}"
          f"（正样本 {len([r for r in rows if r['want']]) - len(misses)}"
          f"/{len([r for r in rows if r['want']])}，"
          f"负样本 不误召回 {len([r for r in rows if not r['want']]) - len(false_hits)}"
          f"/{len([r for r in rows if not r['want']])}）")
    if misses:
        print("  已知会漏（记着它们，别以为是回归）：")
        for q, want, got in misses:
            print(f"      「{q}」 期望 {want} 实际 {got if got else '[]'}")
    if false_hits:
        print("  误召回（这一版接受的那条）：")
        for q, want, got in false_hits:
            print(f"      「{q}」 → {got}")

    # ============================================================
    #  ⑤ 判据：钉的是"我们决定接受的这档表现"，不是"全对"
    #     ★ 为什么不断言 20/20：上面已经证明**做不到**。一个永远红的门禁，
    #       下场就是所有人都学会忽略它。钉住当前这档，任何回归（漏得更多/误召回变多）当场红。
    # ============================================================
    print()
    print("=" * 78)
    check("正样本命中 >= 9/12（低于这个数说明召回真的退化了）",
          len([r for r in rows if r["want"]]) - len(misses) >= 9,
          f"{len([r for r in rows if r['want']]) - len(misses)}/12")
    check("误召回 <= 1 条（多出一条就是阈值/记忆写法出问题了）",
          len(false_hits) <= 1, false_hits)
    _wenyue = st.recall("owner", "温跃层是什么", encode=encode, min_score=rec)
    check("★「温跃层是什么」一条都不召回（手工验收第 4 条就靠这个）", not _wenyue, _wenyue)
    check("★ 别的 uid 的记忆永远不参与（归还隔离）",
          not st.recall("someone-else", "4GB 显存够用吗", encode=encode, min_score=rec))
    if rec != DEFAULT_MIN:
        check(f"memory_store.RECALL_MIN_SCORE 跟标定值一致（{DEFAULT_MIN} vs {rec:.2f}）",
              abs(rec - DEFAULT_MIN) < 1e-9,
              f"把 memory_store.py 里那一行改成 {rec:.2f}，并把上面两个数抄进注释")
    print()
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
