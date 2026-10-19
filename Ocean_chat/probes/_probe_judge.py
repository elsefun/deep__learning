# -*- coding: utf-8 -*-
"""探针：**裁判自己有多少方差**。

【为什么必须量这个】
    跑完 `eval_multihop.py --wide` 之后出现一个说不通的地方：
      MH02 的 `single` 答案原文里明明写着"滤泡细胞合成""血淋巴运输"（= facts_hop1 第 1、2 条），
      裁判判 **0/3**；而 `more` 臂答得更短（160 字 vs 315 字），裁判判 **2/3**。
    答案短的赢、答对的输 —— 这不是检索或模型的问题，**是尺子在抖**。

【这个探针做的事】
    ★ 不重新检索、不重新生成，只拿 CSV 里**已经存下来的答案原文**，反反复复判同一件事。
      把"答案"这个变量彻底冻住，剩下的读数波动**只可能来自裁判**。
      （这就是当初往 CSV 里加 `{arm}_ans` 那一列的用处 —— 没有它，这个实验根本做不了。）

【判据】
    如果同一份答案判 5 次，n_covered 会变 → **裁判方差 ≈ 信号大小**（+8 个百分点那种量级）
      → 那把尺子量不出多跳，**先修尺子再谈多跳**。
    如果 5 次完全一致 → 尺子是稳的，那 0/3 vs 2/3 的差异另有原因，回题面/上下文那边找。

用法（★ 只花裁判的钱，不检索不生成）：
    ../venv/Scripts/python.exe -X utf8 _probe_judge.py
    ../venv/Scripts/python.exe -X utf8 _probe_judge.py 7     # 改成判 7 次
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import csv
import io
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

CSV_PATH = HERE / "eval" / "eval_result_multihop.csv"
SET_JSON = HERE / "data" / "multihop_set.json"
ARMS = ("single", "more", "hop")
GROUPS = (("hop1", "facts_hop1"), ("hop2", "facts_hop2"))


def main(repeat=5):
    from eval import eval_generation as G

    rows = list(csv.DictReader(io.open(CSV_PATH, encoding="utf-8-sig")))
    facts = {r["id"]: r for r in json.load(io.open(SET_JSON, encoding="utf-8"))}

    print(f"拿已存的答案原文反复判，每格 {repeat} 次。只花裁判的钱。\n")
    print(f"{'题':<6}{'臂':<8}{'组':<6}{'判定次数（n_covered）':<34}{'极差':<8}结论")
    print("-" * 82)

    n_unstable = n_cells = 0
    for r in rows:
        rid = r["id"]
        for arm in ARMS:
            ans = r.get(f"{arm}_ans") or ""
            for tag, key in GROUPS:
                pts = facts[rid][key]
                vals, notes = [], []
                for _ in range(repeat):
                    c = G.judge_coverage(pts, ans)
                    if c["coverage"] is None:
                        notes.append(c["cover_note"])
                    else:
                        vals.append(c["n_covered"])
                n_cells += 1
                if notes:
                    print(f"{rid:<6}{arm:<8}{tag:<6}{'（作废）' + notes[0][:26]:<34}{'':<8}跳过")
                    continue
                span = max(vals) - min(vals)
                if span > 0:
                    n_unstable += 1
                flag = "★ 抖" if span > 0 else "稳"
                print(f"{rid:<6}{arm:<8}{tag:<6}{str(vals):<34}{span:<8}{flag}")

    print("-" * 82)
    print(f"★ {n_cells} 格里，{n_unstable} 格判 5 次出不同结果 "
          f"（{n_unstable / max(1, n_cells):.0%}）")
    print(f"  n_points 各格是 3 或 4 —— 极差 1 就等于 25~33 个百分点，")
    print(f"  而 `eval_multihop.py` 要量的多跳净值是 **个位数** 个百分点。")
    print(f"  ⇒ 极差 >= 1 的格子数过半，那把尺子就量不出多跳。")


if __name__ == "__main__":
    n = 5
    for a in sys.argv[1:]:
        if a.isdigit():
            n = int(a)
    main(n)
