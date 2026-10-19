# -*- coding: utf-8 -*-
"""一次性核对：context_builder 自检里那几个"缺号"样本，在库里到底缺不缺。

起因：probe_read_doc.py 随机抽 120 篇，n_runs 全是 1（一篇都没缺段），
      可 context_builder 的自检里有"真实数据"做的缺号用例。
      两边对不上，所以直接查那几个 id。

★ 要分清两件不同的事：
   · 检索路（merge_siblings）：只看到 top-30 **候选**，缺号可能是"那块没被检索到"
   · 精读路（fetch_document）：按 title 查**全部** chunk，缺号只能是"库里真没有"
  这两件事以前被当成一件（文件头那句"缺号只可能是被入库去重删了"）。
跑法：../venv/Scripts/python.exe -X utf8 _chk_gap.py
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from ingest.OREantest import init_milvus_lite, COLLECTION_NAME, fetch_document
from core import context_builder

client = init_milvus_lite()

for probe_ids, label in [([92622, 92623, 92624, 92625, 92626],
                          "20937 那题（自检说缺 92624）"),
                         ([149708, 149709, 149710, 149729, 149730],
                          "33658 那题（自检说两段相隔 20）")]:
    got = client.get(COLLECTION_NAME, ids=probe_ids, output_fields=["title"])
    by_id = {g["id"]: g.get("title", "") for g in got}
    print(f"\n=== {label} ===")
    for i in probe_ids:
        mark = "【库里没有】" if i not in by_id else repr(by_id[i][:46])
        print(f"  {i}: {mark}")

    present = [i for i in probe_ids if i in by_id]
    if not present:
        print("  一条都不在库里 —— 这组样本作废")
        continue
    # 用第一个**存在**的 id 的 title 去捞全篇
    title = by_id[present[0]]
    rows = fetch_document(client, title, COLLECTION_NAME)
    doc = context_builder.assemble_document(rows)
    print(f"  按这个 title 捞全篇 → {doc['n_merged']} 块 / {doc['n_runs']} 段")
    print(f"    ids={doc['ids']}")
    print(f"    库里这个 title 下**一共**有 {len(rows)} 块")
