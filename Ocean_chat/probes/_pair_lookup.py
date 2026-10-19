# -*- coding: utf-8 -*-
"""把 _chain_screen.json 里筛过的 45 对读出来，按 a 查 b / term / 各判据数值。

    ../venv/Scripts/python.exe -X utf8 _pair_lookup.py            # 全列
    ../venv/Scripts/python.exe -X utf8 _pair_lookup.py 15203 ...  # 只查这几个 a
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
rows = json.loads((HERE / "data" / "_chain_screen.json").read_text(encoding="utf-8"))
want = [int(x) for x in sys.argv[1:]]

out = io.StringIO()
for r in rows:
    a = r["a"]
    if want and a not in want:
        continue
    out.write("a=%-6s b=%-6s term=%-14s df=%-4s sim=%-6s share=%-5s "
              "a_rank=%-3s b_rank=%-5s b_via_term=%-4s\n"
              % (a, r["b"], r["term"], r.get("df"), r.get("title_sim"),
                 r.get("shared"), r.get("a_rank"), r.get("b_rank"),
                 r.get("b_rank_via_term")))
    out.write("   A标题: %s\n   B标题: %s\n" % (r.get("a_title", "?"), r.get("b_title", "?")))
print(out.getvalue())
sys.stdout.write("共 %d 对（本次列出 %d 对）\n"
                 % (len(rows), len(want) if want else len(rows)))
