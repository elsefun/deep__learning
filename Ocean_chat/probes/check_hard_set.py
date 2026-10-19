# -*- coding: utf-8 -*-
"""难题集自检：格式合法 + idx 能解析出 title（「gold 真能回答自己的题吗」的前半段）。

用法： python check_hard_set.py
输出： data/_hard_check.txt
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from core import bm25 as bm25_mod  # 只借它的 tokenize（跟挖矿时同一把刀）
import probe_hard as ph                    # 借 overlap_coef，别在这儿重写一份
from eval.eval_retrieval import text_similarity

KB = HERE / "data" / "OceanInstruct-v0.2.json"
HARD = HERE / "eval" / "eval_set_hard.jsonl"
OLD = HERE / "eval" / "eval_set.jsonl"
OUT = HERE / "data" / "_hard_check.txt"

REQ = ("idxs", "lang", "type", "topic", "question", "note")
TYPES = {"multihop", "contrast", "compute"}


def pair_evidence(kb, idxs):
    """给一对 gold 算两个【机器量出来、不靠我嘴上说】的数：

      标题相似度   —— 高 = 两条标题像（对比题的来源），低 = 话题本来就远
      答案重合度   —— 低 = 两份答案说的不是一回事 → 真的是"各占一半"
                     高 = 冗余，一份就够 → 那第二个 gold 就是白加的，会把难度算虚

    注意：重合度低只是『需要两份』的**必要条件**，不是充分条件 ——
    两份都跑题时重合度同样低。所以这张表是佐证，不是判决。
    """
    t = [kb[i]["conversations"][0]["value"].strip() for i in idxs]
    a = [kb[i]["conversations"][1]["value"].strip() for i in idxs]
    if len(idxs) < 2:
        return None
    tsim = min(text_similarity(t[i], t[j])
               for i in range(len(t)) for j in range(i + 1, len(t)))
    aov = max(ph.overlap_coef(set(bm25_mod.tokenize(a[i])), set(bm25_mod.tokenize(a[j])))
              for i in range(len(a)) for j in range(i + 1, len(a)))
    return tsim, aov


def main():
    kb = json.loads(KB.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in HARD.read_text(encoding="utf-8").splitlines() if l.strip()]
    old_idxs = {json.loads(l)["idx"] for l in OLD.read_text(encoding="utf-8").splitlines() if l.strip()}

    bad = []
    cnt = {}
    lines = []
    for i, r in enumerate(rows, 1):
        miss = [k for k in REQ if k not in r]
        if miss:
            bad.append(f"第{i}行缺字段 {miss}")
        if r.get("type") not in TYPES:
            bad.append(f"第{i}行 type 非法：{r.get('type')}")
        if not isinstance(r.get("idxs"), list) or not r["idxs"]:
            bad.append(f"第{i}行 idxs 不是非空 list")
            continue
        if len(set(r["idxs"])) != len(r["idxs"]):
            bad.append(f"第{i}行 idxs 有重复")
        for ix in r["idxs"]:
            if not (0 <= ix < len(kb)):
                bad.append(f"第{i}行 idx {ix} 越界")
            if ix in old_idxs:
                bad.append(f"第{i}行 idx {ix} 与旧评测集撞题")
        if not r.get("note", "").strip():
            bad.append(f"第{i}行 note 是空的（note 是强制的）")
        cnt[r.get("type")] = cnt.get(r.get("type"), 0) + 1

        ev = pair_evidence(kb, r["idxs"])
        ev_s = (f"标题相似 {ev[0]:.3f} / 答案重合 {ev[1]:.2f}" if ev else "单 gold")

        lines.append("")
        lines.append(f"[{i:>2}] type={r.get('type'):<8} lang={r.get('lang')}  "
                     f"topic={r.get('topic')}   {ev_s}")
        lines.append(f"     Q: {r['question']}")
        for ix in r["idxs"]:
            t = kb[ix]["conversations"][0]["value"].strip()
            a = kb[ix]["conversations"][1]["value"].strip()
            lines.append(f"     gold {ix:>6} ({len(a):>4}字): {t}")
        lines.append(f"     note({len(r.get('note',''))}字): {r.get('note','')[:60]}…")

    lines.append("")
    lines.append(f"题数 {len(rows)}  题型分布 {cnt}")
    lines.append("语言分布 " + str({l: sum(1 for r in rows if r.get("lang") == l)
                                 for l in {r.get("lang") for r in rows}}))
    lines.append("全部 gold 数 " + str(sum(len(r["idxs"]) for r in rows)))
    lines.append("")
    lines.append("自检：" + ("全部通过" if not bad else f"{len(bad)} 项有问题"))
    for b in bad:
        lines.append("  - " + b)

    OUT.write_text("\n".join(lines), encoding="utf-8")

    # ---- 同时吐一份"给人逐条核对"的预览：jsonl 一行一题，长 note 在编辑器里没法读 ----
    md = ["# 难题集第一批（10 题）逐条核对稿", "",
          "来源：`eval_set_hard.jsonl`（本文件由 `check_hard_set.py` 自动生成，别手改）。",
          "配比 multihop 4 / contrast 3 / compute 3；zh 7 / en 3。",
          "每题下面留了「批注」一行，你直接在上面改。", ""]
    for i, r in enumerate(rows, 1):
        md.append(f"## {i}. [{r['type']}] {r['topic']}  ({r['lang']})")
        md.append("")
        md.append(f"**问：** {r['question']}")
        md.append("")
        md.append(f"**gold（{len(r['idxs'])} 条）：**")
        for ix in r["idxs"]:
            t = kb[ix]["conversations"][0]["value"].strip()
            a = kb[ix]["conversations"][1]["value"].strip()
            md.append(f"- `{ix}`（答案 {len(a)} 字）{t}")
        md.append("")
        md.append(f"**note：** {r.get('note', '')}")
        md.append("")
        md.append("**批注：** ")
        md.append("")
    (HERE / "eval" / "eval_set_hard_预览.md").write_text("\n".join(md), encoding="utf-8")

    print(f"题数 {len(rows)} / 问题 {len(bad)} → {OUT}")
    print(f"预览 → eval_set_hard_预览.md")


if __name__ == "__main__":
    main()
