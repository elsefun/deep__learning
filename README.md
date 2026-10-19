# 海洋 RAG 问答系统 + 从零实现 83M 语言模型

两个完整项目：

| 目录 | 内容 |
|---|---|
| `Ocean_chat/` | 海洋科学 RAG 问答系统：检索 → 记忆与画像 → Agent 工具循环（7 个工具 + 多步循环） |
| `NLP/lianshuo/` | 从零实现的 83M 参数解码器语言模型（CR Transformer）：RoPE / GQA / SwiGLU / KV Cache + 完整预训练流程 |

> 大文件（模型权重、向量库、语料、日志、虚拟环境）**不在本仓库内**，见文末「仓库不包含的内容」。

---

## 一、环境依赖

### 1. 运行环境

| 项 | 版本 |
|---|---|
| 操作系统 | Windows 11 (10.0.26200) |
| Python | **3.12.6** |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop，**4 GB 显存** |
| NVIDIA 驱动 | 595.97 |
| CUDA（PyTorch 内置） | **11.8**（`torch 2.7.1+cu118`） |
| Git | 2.45.1.windows.1 |

### 2. 核心依赖（`pip list` 实测）

| 包 | 版本 | 用途 |
|---|---|---|
| torch | **2.7.1+cu118** | 全部模型训练 / 推理 |
| torchvision | 0.22.1+cu118 | CV 练习 |
| transformers | **5.13.0** | 加载 Qwen / bge |
| tokenizers | 0.22.2 | 分词 |
| accelerate | 1.14.0 | 模型加载与设备放置 |
| sentence-transformers | 6.0.0 | bge 向量模型 / 重排 |
| sentencepiece | 0.2.2 | Yi tokenizer |
| datasets | 5.0.1 | 语料处理 |
| **pymilvus** | **3.0.1** | Milvus-Lite 向量库（单进程独占锁） |
| fastapi | 0.141.1 | Web 服务 |
| uvicorn | 0.52.4 | ASGI 服务器 |
| jieba | 0.42.1 | 中文分词（BM25 倒排） |
| numpy | 2.4.4 | — |
| pandas | 3.0.3 | 评测结果汇总 |
| scipy | 1.17.1 | 统计 |
| scikit-learn | 1.9.0 | 聚类（`list_topics` 的 K=30） |
| matplotlib | 3.10.9 | 出图 |
| pillow | 12.2.0 | 图像 |
| tqdm | 4.68.3 | 进度条 |
| pymupdf | 1.28.2 | PDF 渲染验收 |
| python-docx | 1.2.0 | 简历生成 |
| requests | 2.34.2 | DeepSeek API 调用 |

### 3. 环境变量

```bash
# ★ 必设：这台机器连 HuggingFace 会超时，且必须在 import transformers 之前设置
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# DeepSeek 云端模式需要（本地 Qwen 模式不需要）
export DEEPSEEK_API_KEY=sk-你的Key
```

> ⚠️ **绝不要把真实 Key 写进代码或提交进仓库**。`Ocean_chat/engines/Ocean_RAG_online.py`
> 里只保留占位符 `sk-在这里粘贴你的Key`。

---

## 二、模型版本

| 模型 | 版本 / 来源 | 大小/规模 | 用途 |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 本地目录 `Ocean_chat/Qwen2.5-1.5b-Instruct/` | 1.5B | 本地回答引擎（默认，4GB 显存可跑） |
| Qwen2.5-3B-Instruct | 本地目录 `Ocean_chat/Qwen2.5-3b-Instruct/` | 3B | 备选，显存紧张未启用 |
| bge-small-zh-v1.5 | `Ocean_chat/bge-small-zh-v1.5/` | 512 维 | 双路向量召回（标题 + 正文） |
| bge-reranker-v2-m3 | `Ocean_chat/huggingface_cache/models--BAAI--bge-reranker-v2-m3` | 交叉编码器 | 精排（候选约 52 → 取 8） |
| DeepSeek `deepseek-chat` | 官方 API | 云端 | 在线模式回答引擎 |
| Yi tokenizer | `NLP/lianshuo/yi-tokenizer/tokenizer.json` | **64000 词表** | CR Transformer 分词 |

### CR Transformer（本项目从零实现）

| 项 | 值 |
|---|---|
| 参数总量 | **83.28 M** |
| 层数 `N_LAYERS` | 10 |
| `d_model` / heads | 512 / 8（GQA：8 个 Q 头，**4 个 KV 头**） |
| 激活函数 | SwiGLU |
| 位置编码 | RoPE |
| 词表 | 64000（Yi） |
| `BLOCK_SIZE` / `batch_size` | 256 / 4 |
| 优化 | warmup 500 步 + 余弦退火，梯度裁剪 |
| 训练轮数 | 3 |

> ★ 坑：词表大小必须用 `max id + 1`（`get_vocab_size()`），**不是** `len(tokenizer)` —— Yi 前者是 64000，后者是 63994。

---

## 三、数据集来源

### 1. Ocean_chat 知识库

| 项 | 说明 |
|---|---|
| 文件 | `Ocean_chat/data/OceanInstruct-v0.2.json`（约 100 MB） |
| 来源 | **浙江大学 ZJUNLP 开源的海洋大模型指令数据** `zjunlp/OceanInstruct-v0.2`（OceanGPT「沧渊」，ACL 2024）；本地经魔搭社区（ModelScope）镜像下载 |
| 上游链接 | https://huggingface.co/datasets/zjunlp/OceanInstruct-v0.2 |
| 规模 | **50228 条**问答对，切块后约 **22 万**条语料块 |
| 格式 | `[{"conversations":[{"from":"human","value":"问题"},{"from":"gpt","value":"答案"}], "id": 1}, ...]` |
| 用途 | 向量库 + BM25 倒排索引的唯一来源；评测集通过行号锚定其中条目 |

### 2. 语言模型预训练 / SFT 语料

| 文件 | 大小 | 说明 |
|---|---|---|
| `NLP/lianshuo/data/pretrain_t2t.jsonl` | 7.8 GB | 中文 t2t 预训练语料，**8,468,827 行** |
| `NLP/lianshuo/data/pretrain_t2t_mini.jsonl` | 1.2 GB | 小规模调试版（1,270,238 行） |
| `NLP/lianshuo/data/sft_t2t.jsonl` | 14 GB | 指令微调语料（当前阶段未使用） |
| `pretrain_train/val/test.npy` | 1016 MB / 4.2 MB / 1 MB | 由 jsonl 经 `pack_pretrain_data.py` 打包成的 token 序列（`block_size=256`） |

> 来源：**MiniMind 开源项目的数据集**（`jingyaogong/minimind`，数据集 `jingyaogong/minimind_dataset`）。
> 判据：本地两个文件行数 **8,468,827 / 1,270,238** 与该数据集逐字一致。
> 均为 `{"text": "..."}` 单字段 JSONL，**未随仓库上传**。

### 3. 海洋大数据（课程实训，`F:\海洋大数据`，共约 35 GB）

| 数据集 | 大小 | 内容 |
|---|---|---|
| 1-全球海洋10年（月平均）多参数格点数据集 | 13.9 GB | 多海洋要素月平均格点场 |
| 2-海洋温度预测数据集 | 2.21 GB | 温度预测任务（见下） |
| 3-全球渔船10年（逐日）作业数据集 | 4.87 GB | 渔船作业逐日记录 |

**温度预测数据集**（目前未开始建模）：

| 项 | 说明 |
|---|---|
| 区域 | 138–141°E，1–4°N |
| 网格 / 深度 | 25 × 25 格点，37 层（0–2000 m） |
| `train_data_target.npz` | `data_train (707, 625, 37, 12)`、`target_train (707, 625, 37, 1)` |
| `test_data.npz` | `(304, 625, 37, 12)`，提交格式 `(304, 11100)` |
| 缺失值 | 无 |

> ★ **量纲陷阱**：X 范围 `[-1.13, 1.73]`，Y 是 `[1.5, 33.8] °C`，不是同一个量，
> 「拿第 12 个月直接当答案」算出的 RMSE 17.5 是假的。
> 真实基线（后 20% 样本）：常数 **0.6735 °C**、逐深度线性回归 **0.3218 °C**。

---

## 四、目录结构（Ocean_chat）

```
Ocean_chat/
├── main_web.py          # 唯一入口：FastAPI + SSE 流式
├── core/                # 纯模块：会话、记忆、画像、上下文、BM25、重排、计算工具
├── engines/             # 回答引擎：Ocean_RAG.py（本地 Qwen）
├── ingest/              # 离线建库：切块 + Milvus + BM25 倒排
├── web/                 # Jinja2 模板与静态资源
├── tests/               # 5 个免费回归套件（共 543 项）
├── eval/                # 付费评测（检索 / 上下文 / 生成 / 记忆 / 画像 / Agent）
├── verify/              # 真机验收脚本
├── probes/              # 一次性排查脚本（保留作为问题定位记录）
├── 自己写/              # 手写复现：BM25、RRF、检索评测
└── docs/                # 开发备忘录、路线图、复习材料
```

运行（先确保已建库）：

```bash
cd Ocean_chat
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../venv/Scripts/python.exe -X utf8 main_web.py
# 浏览器打开 http://127.0.0.1:8000
```

> ⚠️ Milvus-Lite 是**单进程独占锁**：跑评测/测试前先停服务。

---

## 五、仓库不包含的内容

以下内容通过 `.gitignore` 排除，需在本地自行准备：

| 排除项 | 原因 |
|---|---|
| `venv/` | 虚拟环境 |
| `Ocean_chat/Qwen2.5-*`、`bge-small-zh-v1.5/`、`huggingface_cache/` | 模型权重，体积大、可重新下载 |
| `Ocean_chat/data/`、`milvus_lite.db/`、`Ocean_chat/logs/` | 语料、向量库、运行日志（日志含用户提问原文） |
| `NLP/lianshuo/data/`、`model/`、`hf_cache/` | 预训练语料与权重 |
| `mall_ai_agent/` | 独立项目，**含真实 `.env` 密钥** |
| `Ocean_chat/engines/Ocean_RAG_online.py` | 本地保留，未公开 |
| 简历相关 docx / pdf | 个人材料 |

> 因为 `Ocean_RAG_online.py` 未上传，**云端（DeepSeek）模式在本仓库中不可用**，
> 本地 Qwen 模式正常；`tests/test_agent_plumbing.py` 中跨引擎一致性检查会因缺该文件而报错。
