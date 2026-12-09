# -*- coding: utf-8 -*-
"""第一轮 · 数据入库：拿一条**真数据**从 JSON 一路走到"能入库的记录"。

默认**不碰 Milvus**（只读本地向量 bank），所以服务开着也能跑。
加 --db 才会连库打印一条真实记录 —— 那时必须先停服务（Milvus-Lite 单进程独占锁）。

跑法（在 Ocean_chat 目录下）：
    ../venv/Scripts/python.exe -X utf8 probes/_walk_ingest.py
    ../venv/Scripts/python.exe -X utf8 probes/_walk_ingest.py --db
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import time
import tempfile

import numpy as np
from langchain_community.document_loaders import JSONLoader

# ★ 整模块导入，不用 from ... import vec_list
#   因为 load_vector_bank() 里是 `global vec_list; vec_list = [...]`（重新绑定），
#   from-import 拿到的会是**那个旧的空列表**，永远看不到加载结果。
from ingest import OREantest as OE

BASE = _Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "OceanInstruct-v0.2.json"
SHOW_DB = "--db" in _sys.argv
# ★ 默认走 CPU：GPU 上可能在跑训练。bge-small 只有 ~100MB，CPU 上几秒就完。
#   想用 GPU 加 --gpu（并且确认显存够）。
if "--gpu" not in _sys.argv:
    OE.device = "cpu"
    try:
        import torch
        torch.set_num_threads(2)      # 别把训练的 CPU 侧也抢光
    except Exception:
        pass


def sec(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def cut(s, n):
    s = s.replace("\n", " / ")
    return s[:n] + ("…" if len(s) > n else "")


# ============================================================
sec("站 0：原始 JSON 里的一条记录长什么样")
# ============================================================
# 这个文件是 100MB，全量解析太慢；jq ".[]" 是**流式**的，islice 只取前 2 条就停。
# （不能用 jq ".[0:2]"：那会返回**一个**"含 2 条记录的数组"作为单条结果。）
from itertools import islice
raw_loader = JSONLoader(file_path=str(DATA), jq_schema=".[]", text_content=False)
raw = [json.loads(d.page_content) for d in islice(raw_loader.lazy_load(), 2)]
print(f"文件：{DATA.name}   （只取了前 {len(raw)} 条做样本）")
print(f"记录 0 的 keys = {list(raw[0].keys())}")
print(f"conversations 有 {len(raw[0]['conversations'])} 条，"
      f"角色 = {[c['from'] for c in raw[0]['conversations']]}")
print(f"  问：{cut(raw[0]['conversations'][0]['value'], 60)}")
print(f"  答：{cut(raw[0]['conversations'][1]['value'], 100)}")

# ============================================================
sec("站 1：load_Json() → Document")
# ============================================================
# 为了让 load_Json 跑得快，把它要的那 2 条写成临时文件再喂给它 ——
# 走的是**真函数**，不是复制一份逻辑。
tmp = _Path(tempfile.mkdtemp()) / "_walk_sample.json"
tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
docs = OE.load_Json(str(tmp))
print(f"喂进去 2 条 → 出来 {len(docs)} 个 Document")
print(f"[0].page_content 前 100 字：{cut(docs[0].page_content, 100)}")
print(f"[0].metadata 的 key = {list(docs[0].metadata.keys())}")
print(f"[0].metadata['question'] = {cut(docs[0].metadata['question'], 60)}")
print("\n★ 注意这里发生的事：**正文只留了答案**（问题被摘出去当标题）。")
print("  page_content 里没有「问题：...」前缀 —— 那一行是注释掉的。")

# ============================================================
sec("站 2：split_text() → chunk 列表")
# ============================================================
t0 = time.perf_counter()
emb_model = OE.load_embedding()
tok = emb_model[0].tokenizer
print(f"bge 模型加载 {time.perf_counter() - t0:.1f}s（它自带的分词器用来数 token，"
      f"口径和 bge 的 512 上限一致）")

text0 = docs[0].page_content
n_tok = len(tok.encode(text0, add_special_tokens=False))
chunks0 = OE.split_text(tok, text0)
print(f"\n整段答案：{len(text0)} 字符 / {n_tok} token")
print(f"切成 {len(chunks0)} 块，每块 token 数 = "
      f"{[len(tok.encode(c, add_special_tokens=False)) for c in chunks0]}")
n_blank = len([b for b in text0.split("\n\n") if b.strip()])
print(f"原文里非空白的空行分段数 = {n_blank}   ← 和块数对上，说明「空行=边界」")
for i, c in enumerate(chunks0[:4]):
    print(f"  [{i}] {cut(c, 45)}")
print("\n★ 短块不合并：上面每块就是一个独立检索单元。")
print(f"★ 所有 chunk 的 title 都是同一句：{cut(docs[0].metadata['question'], 40)}")

# ============================================================
sec("站 3：embedding —— 两份向量，各嵌一次")
# ============================================================
# （真实入库是对全部 3 万多块一起嵌，这里只嵌样本）
sample_texts = []
sample_titles = []
for d in docs:
    for c in OE.split_text(tok, d.page_content):
        sample_texts.append(c)
        sample_titles.append(d.metadata["question"])

t0 = time.perf_counter()
embs = OE.get_batch_embedding(sample_texts, emb_model)
print(f"content 向量：shape = {np.asarray(embs).shape}   耗时 {time.perf_counter() - t0:.2f}s")

t0 = time.perf_counter()
uniq = list(dict.fromkeys(sample_titles))
uniq_embs = OE.get_batch_embedding(uniq, emb_model)
print(f"title 向量：{len(sample_titles)} 块 → 去重后 {len(uniq)} 句原问题，"
      f"只嵌 {len(uniq)} 次（兄弟块复用）  耗时 {time.perf_counter() - t0:.2f}s")

norms = np.linalg.norm(np.asarray(embs), axis=1)
print(f"每个向量的 L2 范数 = {np.round(norms, 6).tolist()}")
print("★ 全是 1.0 → normalize_embeddings=True 生效 → 内积 == 余弦相似度")
print("  这正是 Milvus 里敢写 metric_type='IP' 的原因。")

# ============================================================
sec("站 4：去重 —— md5 一层 + 向量一层")
# ============================================================
t0 = time.perf_counter()
OE.load_vector_bank()
print(f"本地向量 bank 加载 {time.perf_counter() - t0:.1f}s，里面有 {len(OE.vec_list)} 条")
print(f"去重阈值 SIM_THRESHOLD = {OE.SIM_THRESHOLD}")

md5s = [OE.get_text_md5(t) for t in sample_texts]
md5_hit = [m in OE.md5_set for m in md5s]
print(f"md5 第一层：{sum(md5_hit)}/{len(md5s)} 条直接判定为重复（O(1) 查 set）")

if OE.vec_list:
    bank = np.stack(OE.vec_list, axis=0)          # [N, 512]
    sims = bank @ np.asarray(embs).T              # [N, k]
    mx = sims.max(axis=0)
    for i in range(min(3, len(sample_texts))):
        print(f"  块[{i}] 与全库最大相似度 = {mx[i]:.4f}  → "
              f"{'重复，跳过' if mx[i] >= OE.SIM_THRESHOLD else '新内容，入库'}")
    print(f"\n样本里最大相似度：min={mx.min():.4f}  max={mx.max():.4f}")
else:
    print("bank 是空的（从没入过库）")

# ============================================================
sec("站 5：最终入 Milvus 的记录长什么样")
# ============================================================
rec = {
    "text": cut(sample_texts[0], 40),
    "vector": f"[{len(embs[0])} 个 float]",
    "title_vector": f"[{len(uniq_embs[0])} 个 float]",
    "source": docs[0].metadata.get("source"),
    "title": cut(sample_titles[0], 40),
}
print(json.dumps(rec, ensure_ascii=False, indent=2))
print("\n★ 'id' 不在里面 —— 它是 auto_id，由 Milvus 连续发号。")
print("  下游 C1 拼回原文靠的就是「同 title 且 id 差 1」。")

if SHOW_DB:
    sec("站 6（--db）：从库里捞一条看看")
    client = OE.init_milvus_lite()
    rows = client.query(collection_name=OE.COLLECTION_NAME, filter="id >= 0",
                        output_fields=["id", "title", "source"], limit=3)
    for r in rows:
        print({"id": r["id"], "title": cut(r.get("title", ""), 40),
               "source": r.get("source")})

tmp.unlink(missing_ok=True)
print("\n走完了。")
