import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import pickle      # B1 复活赛：读 bm25.py 建的倒排索引 pickle
import tiktoken
import hashlib
# 导入numpy，负责向量存储、矩阵运算、相似度计算、npz持久化
import numpy as np
# 导入torch，用于判断当前机器是否有GPU
import torch
# Path用于处理文件路径，Windows平台路径兼容性更好
from pathlib import Path
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType
from sentence_transformers import SentenceTransformer
import re
from core import applog  # C3：运维日志。本文件里的"静默降级"（rerank 回退、删损坏的 bank、
                     # 把打不开的 Collection 当不存在）从此都要留痕 —— 详见各处注释。
from core import context_builder  # C1 的纯函数（拼接/裁剪）。★ 它只 import json，不成环，
                        #   也不会把 torch/bge 拖进来 —— 这正是它能被 read_document 复用的原因。

device = "cuda" if torch.cuda.is_available() else "cpu"

#正则表达式捉取级数标题
def normalize_outline_text(text:str) -> str:
    # 把文本按行分割
    lines = text.splitlines()
    #
    out_lines = []
    # 遍历每一行
    for line in lines:
        # 去除行首行尾空白字符
        strip_line = line.strip()
        # 如果行为空则跳过
        if not strip_line:
            out_lines.append("")
            continue
        # 匹配行首大纲标记：1. / a. / i.；只匹配行开头
        # group1 =标记，group2=后面的正文
        # 支持：数字、小写字母、罗马数字 i ii iii iv



def load_Json(data_json):
    # json读取
    get_loader = JSONLoader(
        file_path=data_json,
        jq_schema=".[]",
        text_content=False
    )
    # 创建列表用于存储处理后的文档
    processed_docs = []
    n=0
    # 遍历加载的文档
    for doc in get_loader.lazy_load():
        n+=1
        # 由于text_content=False加载出来的是字符串对象，需要转换为字典对象
        doc_page_content = json.loads(doc.page_content)
        # 获取对话内容
        doc_conversations = doc_page_content["conversations"]

        human_q = doc_conversations[0]["value"].strip()
        AI_get = doc_conversations[1]["value"].strip()
        """
        台风对海滩前滨地形的主要影响是什么？ 
        1. 主要地形变化过程
        a. 水上滩肩破坏：台风带来的强浪和增水导致海滩上部滩肩被侵蚀破坏
        b. 水下岸坡堆积：从滩肩侵蚀的泥沙在水下岸坡区域形成轻微堆积
        c. 水下沙坝侵蚀：泥沙继续向海搬运，导致水下沙坝区域发生侵蚀
    
        2. 主要控制因素
        a. 风动力因素：向岸风产生的表面向岸流和底部离岸流
        b. 波浪因素：增大的波高使破波点向海移动，增强侵蚀能力
        c. 海滩状态：碎波尺度参数增大使海滩呈现消散型特征
    
        3. 次要影响过程
        a. 泥沙向海搬运：形成明显的水下沙坝地形
        b. 周期影响：长重力波作用增强底部侵蚀
        c. 地下水位：落潮时渗流加强后退流的冲刷作用
    
        4. 分区响应特征
        a. 上部堆积-下部侵蚀：在某些条件下出现
        b. 沿岸流作用：加强时导致上部侵蚀、下部淤积
        c. 潮汐影响：涨潮时促进上部堆积
    
        总结：台风主要通过改变水动力条件引发复杂的泥沙搬运过程，导致海滩前滨不同区域出现侵蚀-堆积的差异化响应，整体呈现向海搬运泥沙的消散型演变趋势。
        """
        # print(human_q, AI_get)
        #拼接干净问答文本
        # clean_text = f"问题：{human_q}\n回答：{AI_get}"
        clean_text = f"{AI_get}"

        # print(clean_text)

        #创造新的元信息
        meta_info = {
            **doc.metadata,
            "id":doc_page_content["id"],
            "question": human_q,
        }


        #到这里，由于doc本身就是[Document]对象，所以可以直接更改其内容，变为新的[Document]对象，也就是[document,document,....]
        processed_docs.append(doc.__class__(page_content=clean_text, metadata=meta_info))
        # print(processed_docs)
    return processed_docs
        # if n == 1:
        #     break

# import re
# for doc in processed_docs:
#     # 把所有各类换行组合统一抹平，先干掉\r，再把多换行变成单\n
#     content = doc.page_content.replace("\r","")
#     content = re.sub(r'\n\s*\n', '\n', content)
#     doc.page_content = content
#

# 切分器
def split_text(tokenizer,text:str,budget:int=450) -> list[str]:
    # 把一整条str文本切分成满足要求的段
    """
    把一条"回答"按大纲切成若干 chunk 文本。

       规则：空行 = 块边界，一块一 chunk，绝不把短块合并；
             块超预算(token)才在块内按"子行之间"拆，拆出的非首段补上块首标题行。
       输入：不含"问题："前缀的纯回答文本。返回：[chunk文本...]
    """
    # ===== 第1步：把空行当切分符号，切成块 =====
    blocks = []    # 块列表--> [[块1行1，块1行2...],[块2行1，块2行2...],...]
    cur = []        # 当前块内容列表--> [块1行1，块1行2...], [块2行1，块2行2...], ...
    # 遍历每一行文本
    for line in text.splitlines():# 遍历每一行文本
        # 判断是否为空行
        if line.strip()=="":# 空行
            # 如果当前块不为空，则添加到块列表中，并重置当前块为空
            if cur:
                blocks.append(cur)
                cur = []
        # 如果不是空行，则添加到当前块中
        else:
            cur.append(line)
    # 遍历完，极端情况，当前text没有空号行，整个text是一个块
    if cur:
        blocks.append(cur)

    # 结果列表
    chunks = []

    # 遍历每一个块
    for block in blocks:
        # 在块内的每一行文本末尾添加一个换行符，并拼接成块文本，.strip()去首尾空格
        block_text = "\n".join(block).strip()
        # 如果块文本为空，则跳过
        if not block_text:
            continue
        # ===== 第2步：短块（绝大多数）→ 整块收下 =====
        if len(tokenizer.encode(block_text, add_special_tokens=False)) <= budget:
            chunks.append(block_text)
            continue

        # ===== 第3步：超长块 → 块内按子行重打包 =====
        heading = block[0].strip()  # 块首标题行（去掉缩进，补头时才干净）
        # 存储当前这个超长块里的所有子行，去首尾空格
        sub_lines = [line.strip() for line in block if line.strip()]
        # 拆出若干段
        pieces = []
        # 创建一个列表用于存储当前块的子块
        cur_piece,cur_tok = [],0

        for line in sub_lines:
            line_tok = len(tokenizer.encode(line, add_special_tokens=False))
            # 极端情况，当前行token数超过预算，则单独占一个块，即使后面模型自动截断也无所谓
            if line_tok > budget:
                # 先判断cur_piece里面有没有存好的行，有的话先加到piece中
                if cur_piece:
                    pieces.append(cur_piece)
                    # 清空cur_piece
                    cur_piece , cur_tok = [],0
                # 把当前行单独占一个块
                pieces.append([line])
                continue
            if cur_piece and cur_tok + line_tok > budget:
                # 当前存好的cur_piece如果再加上这一行超预算，则把cur_piece加到piece中，并把这一行加到cur_piece中
                pieces.append(cur_piece)
                cur_piece , cur_tok = [line],line_tok
            else:
                cur_piece.append(line)
                cur_tok += line_tok
        # 如果cur_piece不为空，则加到piece中
        if cur_piece:
            pieces.append(cur_piece)

        for i,piece in enumerate(pieces):
            piece_text = "\n".join(piece).strip()
            if i > 0:
                piece_text = heading + "\n" + piece_text
            chunks.append(piece_text)

    return chunks




#拿到了[document,document,....]后，由于部分文章长度过长，需要切分为更小的document
def get_chunk(processed_docs, tokenizer):
    # splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    #     chunk_size = 400,
    #     chunk_overlap = 60,
    #     separators=["\n\n", "\n", "。", "；", "！", "？"]
    #
    # )
    #
    # #使用splitter对processed_docs进行切分
    # split_docs = splitter.split_documents(processed_docs)

    # print(split_docs)
    # print(len(split_docs))
    # print(len(split_docs[0].page_content))
    # print(len(split_docs[1].page_content))

    split_docs = []
    # 传进来的是[document,document...]
    # 处理成[document,document...]
    # 遍历循环每个document的page_content
    for doc in processed_docs:
        # 取出page_content
        doc_page = doc.page_content
        # 对每一个page文本进行切分
        chunks = split_text(tokenizer,doc_page)
        #遍历切分完的每一个小块
        for chunk in chunks:
            #每个块生成一个新的document文件
            split_docs.append(doc.__class__(page_content=chunk, metadata=dict(doc.metadata)))

    return split_docs
#至此，切分器切分完，已经保证每个document的page_content长度不超过400个token
#调用理解模型词嵌入

# 是否有GPU，决定embedding模型跑在cuda还是cpu，避免在无GPU机器上直接崩
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_embedding():
    # 用模型名加载，HF会先查缓存目录，命中则纯离线加载、不联网
    # 缓存目录是单下划线的那个：完整模型(含 1_Pooling/)之前已下载在那里
    # 注意：本项目下的 bge-small-zh-v1.5 文件夹是从网上下的不完整版，缺 1_Pooling/，不能用
    my_embedding = SentenceTransformer(
        "BAAI/bge-small-zh-v1.5",
        device=device,
        cache_folder=r"F:\deep learning__venv\Ocean_chat\huggingface_cache"
    )
    return my_embedding
#单条文本词嵌入
def get_embedding(text:str, my_embedding):
    emb = my_embedding.encode(text,normalize_embeddings=True)  #L2归一化---x/sqrt(sum(x^2))
    return emb

#批量文本词嵌入
def get_batch_embedding(texts:list[str], my_embedding):
    embs_list = my_embedding.encode(texts,normalize_embeddings=True)  #L2归一化---x/sqrt(sum(x^2))
    return embs_list

# ================= 库版本标识（A/B 总开关） =================
# 每个"库版本" = 一个milvus集合名 + 一个独立去重bank(npz)。老库/新库都留着，互不删除。
#   BUILD_TAG = ""    → 老库：集合 ocean_knowledge / bank data/vector_bank.npz（5列，当前web在用）
#   BUILD_TAG = "_v2" → 新库：集合 ocean_knowledge_v2 / bank data/vector_bank_v2.npz（6列含 title_vector，本次重建目标）
# 想切到哪套库，只改这一个后缀；web / 尺子 / 入库都读这里，改完不用动别的文件。
BUILD_TAG = "_v2"
COLLECTION_NAME = f"ocean_knowledge{BUILD_TAG}"
#定义持久化文件路径：所有向量存储到一个npz文件中
# bank 必须跟着集合名走：用新集合时若沿用旧bank，旧chunk会把新chunk误判成"重复"整批跳过
persist_bank_path = Path(f"./data/vector_bank{BUILD_TAG}.npz")
# 语义重复判定阈值，BGE开启归一化后，内积等价余弦相似度
SIM_THRESHOLD = 0.95

# 内存平行列表1：存储每一条chunk对应的embedding向量，数组元素为np.ndarray
vec_list = []
# 内存平行列表2：存储每一条chunk文本对应的md5摘要字符串
# vec_list[i] 和 md5_list[i] 代表同一条chunk，下标一一对应
md5_list = []
# 额外set集合，加速md5存在性判断，list查询是O(N)，set查询是O(1)
md5_set = set()

def load_vector_bank():
    """
    程序启动时执行：从本地npz文件加载历史已经入库的向量与md5
    如果文件不存在，代表第一次运行，直接空列表
    """
    global vec_list, md5_list, md5_set
    #清空内存，，防止重复加载叠加旧数据
    vec_list.clear()
    md5_list.clear()
    md5_set.clear()

    # 判断持久化文件是否存在
    if persist_bank_path.exists() and persist_bank_path.stat().st_size > 0:

        try:
            # 读取npz压缩文件，allow_pickle=True支持读取字符串对象数组
            npz_file = np.load(persist_bank_path, allow_pickle=True)
            # 取出全部向量数组 shape = [N, 512] N为已有chunk数量
            vec_arr = npz_file["vectors"]
            # 取出全部md5字符串数组
            md5_arr = npz_file["md5s"]

            # 将numpy数组转为python list，存入内存向量列表
            vec_list = [vec_arr[i] for i in range(len(vec_arr))]
            # 将numpy数组转为python list，存入md5字符串列表
            md5_list = [md5_arr[i] for i in range(len(md5_arr))]
            # 同步构建md5集合，用于快速查找
            md5_set = set(md5_list)

        except Exception as e:
            # ★ C3：这一处"删文件"是**破坏性**的，原先却和"文件不存在"共用一条静默路径。
            # 问题不在删不删，在于**一次瞬时错误 = 永久丢去重状态**：
            #   · np.load 抛异常的原因不只有"文件损坏" —— 磁盘 IO 抖动、被杀毒软件
            #     锁住文件、上一次写入到一半被中断，都会抛；
            #   · 删掉之后 bank 归零，下次全量入库时**旧 chunk 全部重新入库一遍**
            #     （去重失效 ⇒ 库变大、检索变慢，而且没人知道为什么）。
            # 所以：① 删之前**改名留证**，不是 unlink，出问题还能捞回来；
            #       ② 大声报出来（print 给人看 + applog 给事后查）。
            bak = persist_bank_path.with_suffix(persist_bank_path.suffix + ".corrupt")
            try:
                persist_bank_path.replace(bak)     # 改名而不是删除：保留证据
                moved = f"已改名为 {bak.name}"
            except Exception as e2:
                moved = f"（连改名都失败了：{e2!r}）"
            print(f"警告：向量bank读取失败，本次从空去重库开始：{e}；{moved}")
            applog.log_degraded(
                f"向量bank读取失败 → 去重状态归零（这批 chunk 会全部重新入库一遍）；{moved}",
                repr(e))
            vec_list = []
            md5_list = []
            md5_set = set()

    else:
        # 文件不存在 / 文件是空，直接空初始化
        vec_list = []
        md5_list = []
        md5_set = set()

    # 打印加载完成提示，显示已经记录多少条chunk
    print(f"加载本地向量bank，已记录 {len(vec_list)} 条chunk")

def save_vector_bank():
    """
    全部chunk入库完成之后调用，把内存vec_list、md5_list持久化写入npz二进制文件
    不要在循环内部每条都调用，会产生频繁磁盘IO，性能很差
    """
    # python向量list转为numpy二维数组
    vec_arr = np.array(vec_list)
    # md5字符串list转为numpy object类型数组，用来存放字符串
    md5_arr = np.array(md5_list, dtype=object)

    # np.savez_compressed：压缩保存，生成npz文件
    # 内部存储两组数据，key分别为 vectors 和 md5s，读取时key必须对应
    np.savez_compressed(persist_bank_path, vectors=vec_arr, md5s=md5_arr)

def get_text_md5(text: str):
    """
    输入chunk原始文本，返回该文本的md5摘要字符串
    文本完全一致，md5一定相同；任意字符改动，md5完全变化
    :param text: chunk的page_content文本
    :return: 32位md5十六进制字符串
    """
    # 字符串转utf-8字节流，送入md5哈希
    m = hashlib.md5(text.encode("utf-8"))
    # hexdigest 获取十六进制格式摘要返回
    return m.hexdigest()

def is_chunk_duplicate(new_vec: np.ndarray, new_md5: str):
    """
    核心去重判断函数
    两层判断：1.md5完全文本重复；2.向量内积语义高度相似
    :param new_vec: 新chunk生成的embedding向量，必须归一化
    :param new_md5: 新chunk文本的md5摘要
    :return: True代表是重复chunk，应当跳过入库；False代表不重复，可以入库
    """
    # 第一层：md5快速判断，命中说明文本完全一模一样
    if new_md5 in md5_set:
        return True

    # 如果内存bank里面一条记录都没有，直接判定不重复
    if len(vec_list) == 0:
        return False

    # 将内存全部存量向量堆叠成二维矩阵 [N,512]
    bank_vecs = np.stack(vec_list, axis=0)

    # 矩阵乘法：[N,512] @ [512,] = [N,]，一次性算出新向量和全部存量向量的内积
    sims = bank_vecs @ new_vec
    # 获取所有相似度里面最大的那一个值
    max_sim = float(np.max(sims))

    return max_sim >= SIM_THRESHOLD

#测试
# text = split_docs[0].page_content
# emb = get_embedding(text)
# print(emb)
# print(emb.shape)

#至此，词嵌入完成，可以保存词嵌入结果到milvus
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType

def init_milvus():
    #链接milvus
    connections.connect(
        alias="default",
        host="127.0.0.1",
        port="19530"
    )

    #字义字段
    fields = [
        FieldSchema(name='id',dtype=DataType.INT64,is_primary=True,auto_id=True),
        FieldSchema(name='text',dtype=DataType.VARCHAR,max_length=4000),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=512),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=500),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="海洋知识库RAG集合"
    )

    collection_name = COLLECTION_NAME
    # 如果集合不存在就新建
    # ★ C3：这里原是**裸 `except:`**（连 KeyboardInterrupt / SystemExit 一起吞）。
    # 它的本意只是"集合不存在 → 那就建一个"，但裸 except 把**任何**失败都当成
    # "集合不存在"：连不上 Milvus、schema 不兼容、权限问题，全都会被吞掉，
    # 然后去 `create` 一个 —— 于是报错变成一堆跟真实原因毫不相干的"建表失败"。
    # 现在的形状：只兜 Exception（Ctrl-C 能正常中断），且**留痕**。
    try:
        coll = Collection(collection_name)
    except Exception as e:
        applog.log_degraded(
            f"Collection({collection_name}) 打不开 → 按'集合不存在'处理，尝试新建",
            repr(e))

    # 创建索引，向量字段vector，索引类型IVF_FLAT，度量IP（内积，因为向量归一化）
    index_params = {
        "index_type": "IVF_FLAT",
        "metric_type": "IP",
        "params": {"nlist": 128}
    }
    # 已建过索引则跳过，避免重复创建报错
    if not coll.has_index():
        coll.create_index(field_name="vector", index_params=index_params)

    # 加载集合到内存，必须！否则不能检索
    coll.load()

    return coll

def init_milvus_lite():
    """嵌入式Milvus-Lite，不需要docker，数据存项目目录"""
    # 建/查哪个库由顶部 BUILD_TAG 决定（ocean_knowledge 老库或 ocean_knowledge_v2 新库）
    collection_name = COLLECTION_NAME

    # ★ C3：Milvus-Lite 是**单进程独占锁**——同一个 milvus_lite.db 同时只能有一个
    # 进程打开它。这是本项目反复踩的坑：网页开着的时候去跑 eval_*.py 尺子，
    # 或者上一次的 python 没退干净，第二个进程必然在半路炸。
    # 在此之前它抛的是一坨 DataDirLockedError 的裸堆栈，跟"你库被占用了"隔着十万八千里
    # —— 每次都要重新推一遍才反应过来。现在翻译成人话 + 给出可操作的动作。
    try:
        client = MilvusClient(
            alias="default",
            # ★ 2026-10-17：**必须钉在项目目录**，不能写 "./milvus_lite.db"。
            #   相对路径是跟着**启动时的工作目录**走的 —— 在上一级目录敲
            #   `python Ocean_chat/main_web.py`，它就会在那个目录里新建一个
            #   **空库**（下面是 `if not coll_exist: 建集合`，于是建出一个 0 条数据的
            #   collection），然后每次检索都**返回 0 条、不报错、不留痕**。
            #   实际代价：一次真机验收全红，查了半天才发现是库开错了地方。
            uri=str(Path(__file__).resolve().parent.parent / "milvus_lite.db")
        )
    except Exception as e:
        applog.log_exception("Milvus-Lite 打开失败（多半是库被另一个进程占用）", e)
        raise RuntimeError(
            "打不开 milvus_lite.db：它被**另一个进程**占着（Milvus-Lite 是单进程独占锁）。\n"
            "  最可能的两种情况：\n"
            "    ① 网页服务（main_web.py）还开着 —— 想跑全量尺子就先把它关掉；\n"
            "    ② 上一次的 python 进程没退干净 —— 任务管理器里结束掉，或换个终端重来。\n"
            f"  原始报错：{e}"
        ) from e
    # ========= 集合存在性判断 =========
    coll_exist = client.has_collection(collection_name=collection_name)

    if not coll_exist:
        # 集合不存在：新建集合
        print(f"[Milvus-Lite] 集合不存在，创建集合 {collection_name}")
        fields = [
            FieldSchema(name='id', dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name='text', dtype=DataType.VARCHAR, max_length=4000),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=512),
            FieldSchema(name="title_vector", dtype=DataType.FLOAT_VECTOR, dim=512),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=500),
        ]
        schema = CollectionSchema(fields=fields, description="海洋知识库RAG集合")
        client.create_collection(
            collection_name=collection_name,
            schema=schema
        )
    else:
        # 集合已经存在，直接复用，不删除旧数据
        print(f"[Milvus-Lite] 检测集合已存在，直接复用，保留原有向量")

    # ========= 判断索引是否存在，谁缺就给谁补建索引 =========
    index_list = client.list_indexes(collection_name=collection_name)
    # 需要补索引的字段：vector(内容向量) 和 title_vector(原问题向量)
    need_index_fields = [f for f in ("vector", "title_vector") if f not in index_list]

    if need_index_fields:
        print(f"[Milvus-Lite] 字段 {need_index_fields} 索引不存在，开始构建IVF_FLAT索引 nlist=64")
        index_params = client.prepare_index_params()
        for f in need_index_fields:
            index_params.add_index(
                field_name=f,
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 64}
            )
        client.create_index(
            collection_name=collection_name,
            index_params=index_params
        )
        print("[Milvus-Lite] 索引构建完成")
    else:
        print("[Milvus-Lite] vector / title_vector 索引均已存在，跳过建索引")

    # 加载集合到内存，必须！否则不能检索
    # ====================== ✅重点补上这一行！新版MilvusClient加载集合 ======================
    client.load_collection(collection_name=collection_name)
    # ⚠️ C3：这行原本是 "[Milvus-Lite] ✅集合已经加载进内存…"，那个 ✅ 会在
    # 中文 Windows 的 GBK 控制台上抛 UnicodeEncodeError —— 而本函数是
    # **main_web 在 import 那一刻就调用的**，于是服务根本起不来。
    # 更坑的是它抛在**函数体内部**：main_web 顶部那两行 print 是"模块级"，
    # 一眼能看到；这行藏在 init_milvus_lite 里，扫一遍源码顶部是扫不到的。
    # （test_degradation.py 第 1 节第一版就是这么被骗过去的：它只看了顶层语句，
    #   报了全绿 —— 直到真拿 PYTHONIOENCODING=gbk 跑一次 import 才露馅。
    #   现在第 1 节会顺着"main_web 在 import 期调用了哪些函数"往里再扫一层。）
    print("[Milvus-Lite] 集合已经加载进内存，可以执行向量检索")
    # ★ 2026-10-17：顺手把"开了哪个库、里面有多少条"打出来。
    #   理由就是上面 uri 那条注释的代价：空库的症状是"检索永远 0 条、一切正常"，
    #   跟"库里真有数据但没召回"长得一模一样。给一个**一眼能验的数**，
    #   启动那一屏就能看出开错没有（0 条 = 一定开错了）。
    try:
        _n = client.query(collection_name=collection_name, filter="",
                          output_fields=["count(*)"])
        _n = _n[0].get("count(*)") if _n else "?"
        print(f"[Milvus-Lite] 库路径 = {Path(__file__).resolve().parent.parent / 'milvus_lite.db'}")
        print(f"[Milvus-Lite] {collection_name} 现有 {_n} 条数据")
    except Exception as e:
        # 数不出来不影响检索本身，别让这行"体检"把服务带崩
        print(f"[Milvus-Lite] 条数查询失败（不影响检索）：{e}")

    return client


def rrf_search(client, collection_name, query_emb, top_k=8, each_k=8, rrf_k=60):
    """双路向量检索 + RRF(倒数排名融合) 合并，返回前 top_k 条chunk。

    为什么双路：vector字段=答案内容语义；title_vector字段=原问题语义。
    只搜内容，出题角度换一换就丢了；加上"原问题"这条路，能先把"整道QA"找回来。
    RRF不拼原始分(两个字段的分数范围不可比)，只按各自排名给 1/(rrf_k+名次)，再相加排序。
    两个字段同属bge同一个向量空间，所以 query_emb 传一份即可，拿它分头去两个字段搜。
    """
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}
    query = query_emb.tolist() if hasattr(query_emb, "tolist") else query_emb
    field_hits = []
    for anns_field in ("vector", "title_vector"):
        res = client.search(
            collection_name=collection_name,
            data=[query],
            anns_field=anns_field,
            search_params=search_params,
            limit=each_k,
            output_fields=["text", "source", "title"],
        )
        field_hits.append(res[0])

    # 用chunk的id当身份：同一id出现在几路里，它的RRF分就累加几份 → 双路都命中的chunk会明显靠前
    score_map = {}
    for hits in field_hits:
        for rank, hit in enumerate(hits, start=1):   # 名次从1开始
            ent = hit["entity"]
            cid = hit["id"]
            if cid not in score_map:
                score_map[cid] = {"id": cid, "score": 0.0,   # id 给 C1 拼接用（见 rerank_search 里的说明）
                                  "text": ent["text"], "title": ent["title"], "source": ent["source"]}
            score_map[cid]["score"] += 1.0 / (rrf_k + rank)   # RRF核心公式

    fused = sorted(score_map.values(), key=lambda x: x["score"], reverse=True)
    return fused[:top_k]


def rrf_fuse_lists(hit_lists, top_k=8, rrf_k=60):
    """把 N 路"已各自排好序的命中列表"融合成一份 top_k（RRF 多路版）。

    跟 rrf_search 是同一套 RRF 公式，区别只在输入形态：
      这里每路已经是平铺的 dict 列表，元素至少要带 'id' 当身份，
      可附带 title/text/source 元数据，按该路相关度从高到低排好。
    于是"BM25 路"这种不是从向量字段搜来的结果，也能一起融进来。
    """
    score_map = {}
    for hits in hit_lists:
        for rank, hit in enumerate(hits, start=1):   # 名次从1开始
            cid = hit["id"]
            if cid not in score_map:
                score_map[cid] = {"id": cid, "score": 0.0}   # id 给 C1 拼接用
                # 首次见到这个id：把元数据抄进来（之后的来路只加分，不再覆盖）
                for k in ("text", "title", "source"):
                    if k in hit:
                        score_map[cid][k] = hit[k]
            score_map[cid]["score"] += 1.0 / (rrf_k + rank)   # RRF核心公式
    fused = sorted(score_map.values(), key=lambda x: x["score"], reverse=True)
    return fused[:top_k]


# ============================================================
# Rerank（B2）：双路召回候选池 → 交叉编码器精排 → 前 top_k
# 尺子实测(标题+正文版)：hit@1=96% / hit@3=100% / hit@8=100%（A5双路 76/96/96）
# ============================================================
_MODEL_CACHE = str(Path(__file__).resolve().parent.parent / "huggingface_cache")  # 与 bge 共用的模型缓存(F盘)
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_MAXLEN = 512    # 提问+标题+正文 拼一起；库内 chunk 切分已 ≤~450 token，512 装得下且够快
RERANK_RECALL = 30     # 每路向量召回多深当候选池（粗召回求别漏）
_reranker = None       # 懒加载单例：server 只有第一次真正检索才加载，避免 import 即吃显存
_reranker_broken = False   # 失败闩：第一次加载失败(常见=显存不足)就整进程禁用，别每问一题都重试烧时间


def load_reranker():
    """加载 B2 精排模型（懒加载 + 单例缓存）。下载/路径跟 bge 同一套：模型名 + 缓存目录。"""
    global _reranker, _reranker_broken
    if _reranker_broken:
        raise RuntimeError("reranker 此前加载失败(常见=4GB 显存装不下 qwen+bge+reranker)，本进程已禁用，回退 A5 双路 RRF")
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder   # 懒 import：不拖慢非检索脚本
            _reranker = CrossEncoder(RERANK_MODEL, cache_folder=_MODEL_CACHE,
                                     max_length=RERANK_MAXLEN, device=device)
        except Exception as e:
            _reranker_broken = True      # 记录失败，之后提问直接快进到回退，不再重复加载
            # ★ C3：翻闩是"降级决定"，必须留痕 —— 否则这一整进程的检索质量都掉了
            # （hit@1 96%→76%），而日志里只有"加载失败"四个字，看不出后果。
            applog.log_degraded("reranker 加载失败 → 本进程永久禁用精排，全走 A5 双路 RRF", repr(e))
            raise RuntimeError(f"reranker 加载失败：{e}") from e
    return _reranker


def _mark_reranker_broken(e):
    """★ C3：推理期失败也要翻闩 —— 这不是新增功能，是补上一个**注释早已承诺、
    代码却没做到**的行为。

    上面 _reranker_broken 的注释写着"第一次失败就整进程禁用，别每问一题都重试烧时间"。
    但它原先只在**加载**失败时翻。推理期的 OOM 是更常见的那个（4GB 显存，
    qwen + bge + reranker 抢显存，加载得进去不等于 batch 跑得动）：
    predict() 抛 OOM 时 _reranker 已经非 None、闩还是 False
    → **下一题原样再 OOM 一遍**，一晚上每题多烧几十秒，而且没人知道为什么慢。

    翻闩之后下次直接走回退，且下面 rerank_search 的 except 会 log_degraded 报出来。
    """
    global _reranker_broken
    _reranker_broken = True
    applog.log_degraded("reranker 推理期失败（多半是显存不足）→ 本进程禁用精排，改走双路 RRF", repr(e))


# ------------------------------------------------------------
# B1 复活赛：BM25 只补料、不投票
# ------------------------------------------------------------
# 为什么要有这一段（B1 的教训）：
#   B1 把 BM25 当成"第三路"塞进 rrf_fuse_lists 投票，结果是 hit@8 最高(90%)、
#   all@8 最低(40%) —— 它救回 39708 的同时，把别的题的"拿全"挤掉了。
#   原因很直白：RRF 是**名次投票**，一个只认字面词的检索器，投出来的名次里
#   混着大量"字面撞上但不是答案"的邻居，票数被稀释。
#
#   改成"只补料"：BM25 找到的条目**丢进候选池就完事**，不参与任何名次。
#   进池之后它要跟向量召回的每一条一样，被 reranker 拿 (提问,标题+正文) 打分。
#   → 它唯一的作用是把"字面命中但向量没看见"的条目**送到精排面前**，
#     能不能留下来由 reranker 说了算。合得来就留，合不来就沉底，不会挤掉谁。
#
# 为什么索引建在 title 上（而不是正文）：
#   title = 那条 QA 的原始问法。用户提问和它比，是"问法对问法"，字面重叠最可靠；
#   正文版的 223k chunk 里，同一件事会被切成好几块，BM25 的文档长度和词频都被切碎，
#   而且兄弟 chunk 会互相抢名次（top-8 里可能 5 条都是同一篇的碎片）。
#   按 title 去重后只剩 ~5 万篇，一篇一票，正是我们要的。
_BM25_INDEX = {}      # {(collection, field): index 或 None}  —— None = 找过、没有，别每次重找

# ★ 补几条 —— 上线的值，2026-09-19 扫出来的（sweep_bm25_pool.py hard，10 题难题集）
#
#   bm25_pool    all@3    all@5    all@8   recall@8
#          0     5/10     7/10     8/10        85%   ← 不补（原 D 路）
#          5     6/10     9/10    10/10       100%
#         10     6/10     9/10    107/10       100%   ← 取这个
#         20     6/10     9/10    10/10       100%
#         50     5/10     8/10    10/10       100%   ← 中段开始掉，**稀释**
#
#   [5, 20] 是平台期，三个点逐位相同；50 明显把 gold 往后挤（池子 52→98，精排挤不下）。
#   平台期上取 10 而不是 5：多花不了什么钱（池子 ~52→~57，精排 +10%），
#   但留一点余量 —— 扫出来的是"我按 gold 答案写出来的题"，真实提问的用词未必这么贴。
#
#   ⚠️ 这个值来自 10 道题的尺子。别把它当成精确到个位的结论，
#      它只说明"5~20 之间随便取一个都远好于不补，超过 20 要当心"。
BM25_POOL_PROD = 10

# 为什么补料用 title 版而不是 B1 那份正文版 —— 两个理由，都是量出来的：
#
# ① 内存。倒排表在 Python 里是 `词 -> [(文档号, 词频), ...]`，每个元组和每个整数
#    都是独立对象，内存开销远大于磁盘文件：
#        title 版（5.0 万篇）  磁盘  5.7 MB → 内存 **+72 MB**，加载 0.14 s
#        正文版（22 万 chunk） 磁盘 85   MB → 内存 **+958 MB**（峰值 1088 MB）
#    13 倍。B1 那份索引光常驻内存就要近 1 GB —— 这台 4GB 显存的机器上装不下它，
#    换句话说 **B1 就算指标好看也不具备上线条件**，这一点当年没量过。
#
# ② 中段名次。两者 all@8 都能到 100%，但 title 版 N=5 就到顶，正文版要 N=20；
#    同样 N=20 时 title 版的 all@3/all@5 更好（6/10、9/10 vs 5/10、7/10）。
#    原因是正文版一个 QA 被切成 ~4.5 块，BM25 的文档长度和词频被切碎，
#    同一篇的碎片还会在 top-20 里互相抢名次。
#
# 一句话：**「只补料不投票」是提分的原因，「建在 title 上」是省钱省内存的原因。**
# 同一份正文索引，当年投票 → all@8 40%；现在只补料 → all@8 100%。


def load_bm25_index(collection_name, field="title"):
    """读 bm25.py 建好的 pickle。没有就返回 None（并在日志里留痕，不静默降级）。

    ★ 这里 import bm25 是懒加载：bm25.py 启动时要 jieba 加载用户词典（几十毫秒），
    只有真的开补料才付这个钱。bm25.py 顶层**不 import OREantest**（它那几个
    cmd_* 才 import），所以这样互相引用不会绕成环。
    """
    key = (collection_name, field)
    if key in _BM25_INDEX:
        return _BM25_INDEX[key]
    idx = None
    try:
        from core import bm25 as _bm25
        p = _bm25.index_path(collection_name, field)
        if p.exists():
            with open(p, "rb") as fh:
                idx = pickle.load(fh)
        else:
            # ★ C3 规矩：降级必须留痕。用户以为 BM25 在帮忙，实际一条没补上，
            # 只体现为"检索质量就是没变好"——这种安静是最难查的。
            applog.log_degraded(
                f"BM25 补料已开但索引不存在（{p.name}）→ 本次检索退化成纯向量双路",
                f"先跑：python bm25.py full --field {field}")
    except Exception as e:
        applog.log_degraded("BM25 索引加载失败 → 本次检索退化成纯向量双路", repr(e))
    _BM25_INDEX[key] = idx          # 失败也缓存（None），别每问一题重读一次盘
    return idx


def bm25_supplement(client, collection_name, query_text, n, pool, field="title"):
    """用 title 版 BM25 找 top-n，把**池子里还没有的**条目补进 pool（原地修改）。

    返回净增条数。补进来的条目带 "bm25" 字段记着它的 BM25 名次 —— 只用于事后
    排查（"这条究竟是向量找的还是 BM25 找的"），rerank_search 排序时完全不看它。
    """
    index = load_bm25_index(collection_name, field)
    if index is None:
        return 0
    from core import bm25 as _bm25
    hits = _bm25.full_search(index, _bm25.tokenize(query_text), top_k=n)
    ids = [index["doc_ids"][di] for di, _ in hits]
    new_ids = [i for i in ids if i not in pool]
    if not new_ids:
        return 0
    got = client.get(collection_name, ids=new_ids, output_fields=["title", "text", "source"])
    rank_of = {index["doc_ids"][di]: r for r, (di, _) in enumerate(hits, 1)}
    added = 0
    for row in got:
        cid = row["id"]
        if cid in pool:
            continue
        pool[cid] = {"id": cid, "title": row.get("title", ""), "text": row.get("text", ""),
                     "source": row.get("source", ""), "bm25": rank_of.get(cid, 0)}
        added += 1
    return added


# ============================================================================
#  read_document 的取数：把"模型给的标题"对成精确 title，再捞全篇
#
#  为什么这一整块是必要的（不是把检索再写一遍）：
#    检索给的是【片段】—— top-8 份资料，每份几块，加起来仍是全库的零头。
#    精读给的是【一篇的全部】：用户/模型点名要哪篇，就把那篇从头到尾还原出来。
#    ★ 没有它，以后的多跳循环就是"问四次同一件事"—— 每一步都在重新检索片段，
#      永远拿不到一篇完整的正文。
# ============================================================================
READ_DOC_TITLE_TOPK = 3      # 标题模糊匹配取前几名，再挑第一个真能换回标题的
READ_DOC_MAX_ROWS = 1000     # 一篇最多几个 chunk（正常不超过 20，跟 probe_c1 同量级）


def _esc_expr(s: str) -> str:
    """把字符串塞进 Milvus 的 filter 表达式前先转义，免得标题里的引号把语句拆了。

    ★ 跟 probe_c1.py 里的 esc **逐字一样**。本来该共用一份，但 probe_c1 是探针、
      这里是生产，谁都不该 import 谁 —— 所以只能照抄，并在测试里钉住这两份一致。
      这份转义已经在 25 道真题的真实 title 上跑通过。
    """
    return s.replace("\\", "\\\\").replace('"', '\\"')


def find_title(client, query_title, collection_name=COLLECTION_NAME, field="title"):
    """把"模型给的标题"对成库里的**精确 title**。返回 (title, 分数)；找不到 → ("", 0.0)。

    为什么不能拿它直接去精确匹配：
      模型看到的标题是 context_builder._flat_title 压过、**截断到 80 字**的
      （超长会带 "…"）→ 拿它当完整 title 精确匹配，必然 0 命中。
    为什么用 BM25 而不是向量：
      标题匹配是**字面**的（同一道题的标题就是同一串字），BM25 刚好；
      而且 title 索引（5 万篇）已经建好躺在 data/ 下，**零额外成本**。

    ★ 为什么取 top-3 再挑，不是取 top-1：
      BM25 命中的是 milvus 主键，还得 client.get 换回 title ——
      index 是按 title 去重建的，doc_ids[doc_i] 指向该 title 的**第一个 chunk**，
      万一那条在库里查不到（极少见），top-3 里还能有下一个顶上，比直接认输有用。
    """
    index = load_bm25_index(collection_name, field)
    if index is None:
        return "", 0.0
    from core import bm25 as _bm25
    hits = _bm25.full_search(index, _bm25.tokenize(query_title), READ_DOC_TITLE_TOPK)
    hits = [(di, sc) for di, sc in hits if sc > 0]     # 分为 0 = 查询词一个都没对上
    if not hits:
        return "", 0.0
    ids = [index["doc_ids"][di] for di, _ in hits]
    try:
        got = client.get(collection_name, ids=ids, output_fields=["title"])
    except Exception as e:
        applog.log_degraded("read_document：BM25 命中换回标题失败", repr(e))
        return "", 0.0
    by_id = {g["id"]: g.get("title", "") for g in got}
    for di, sc in hits:                                # 保持 BM25 的名次顺序
        t = by_id.get(index["doc_ids"][di])            # t = 换回来的精确 title
        if t:
            return t, float(sc)
    return "", 0.0


def fetch_document(client, title, collection_name=COLLECTION_NAME):
    """按**精确 title**捞一个 QA 的全部 chunk，返回 [{id,title,text}]（已按 id 排好）。

    找不到返回 []，并且**留痕** —— "用户点了精读却什么都没读到"和"这篇本来就是空"
    在现象上长得一模一样，不留痕就永远查不出来（C3 那条"降级必须留痕"的规矩）。
    """
    try:
        rows = client.query(collection_name=collection_name,
                            filter=f'title == "{_esc_expr(title)}"',
                            output_fields=["id", "title", "text"],
                            limit=READ_DOC_MAX_ROWS)
    except Exception as e:
        applog.log_degraded(f"read_document：按标题捞正文失败（{title[:40]}）", repr(e))
        return []
    if not rows:
        # ★ 精确 title 是我们自己从库里捞回来的，理论上必然 >0 —— 所以真出现 0 命中，
        #   不是"这篇没有"，而是**这次查询本身出了问题**（标题里的换行把 filter 拆了
        #   是最可能的一种）。这种情况必须留痕，不能伪装成"没找到"。
        applog.log_degraded(f"read_document：标题精确匹配 0 命中（{title[:40]}）",
                            "标题里可能带引号/换行，或 filter 表达式被截断")
        return []
    rows.sort(key=lambda r: r["id"])                   # r = 一行 chunk；按 id = 原文顺序
    return rows


def read_document(client, title_query, collection_name=COLLECTION_NAME,
                  budget=context_builder.READ_DOC_MAX_CHARS):
    """★ read_document 工具的**全部取数逻辑**，一个入口 —— 调用方只要 fake 这一个就能测。

    三步：
      ① find_title    —— BM25 标题索引把"模型给的标题"对成精确 title
      ② fetch_document—— 按精确 title 捞这一篇的全部 chunk
      ③ assemble_document —— context_builder 的纯函数，按 id 连续段还原成正文

    :param title_query: 模型给的标题，**可能是被截断/压平过的**，所以要先对一遍
    :param budget:      正文的字符上限（默认 context_builder.READ_DOC_MAX_CHARS）
    :return: (doc, note)
        doc  —— 成功时是给前端和模型用的资料 dict；失败时 None。
                形状**故意跟检索回来的那一份对齐**（title/ids/text/n_merged）——
                这样 sources 卡片、日志字段、模型看到的格式统统直接复用，
                网页那边一行 JS 都不用改。多出来的键：n_runs / truncated / kind / score。
                ★ score 是 **BM25 分、不是精排分**，两种分不可比 ——
                  所以带 kind 标记，前端据此换一种说法（不能拿它冒充"相关度"）。
        note —— 失败原因（**人话，能直接喂给模型看**）。成功时 ""。
    """
    title_query = (title_query or "").strip()
    if not title_query:
        return None, "没给出要读哪一篇的标题。"

    title, score = find_title(client, title_query, collection_name)
    if not title:
        return None, (f"知识库里没有标题跟「{title_query[:60]}」对得上的资料。"
                      f"换个说法、或者先用 search_knowledge 检索一次拿到准确标题。")

    rows = fetch_document(client, title, collection_name)
    if not rows:
        return None, f"找到标题《{title[:60]}》但一篇正文都没取回来（可能是库读取出了问题）。"

    doc = context_builder.assemble_document(rows, budget)
    if doc is None:                                    # rows 非空时走不到，防御而已
        return None, "这篇取回来了但内容是空的。"
    doc["score"] = round(score, 2)                     # ★ BM25 分，不是精排分（见 docstring）
    doc["kind"] = "doc"                                # 给前端认：这是"精读全文"，不是"检索片段"
    return doc, ""


def rerank_search(client, collection_name, query_emb, query_text, top_k=8,
                  recall=RERANK_RECALL, include_title=True, reranker=None,
                  bm25_pool=0, bm25_field="title"):
    """
    B2 生产检索：content / question 两路向量各召回 recall 条合成候选池，
    再用 reranker 对每条 (提问, chunk的标题+正文) 精排打分，取前 top_k。

    为什么召回要 recall=30 而不是直接 8：gold 常常落在第 6~30 名（尺子解剖过 27565），
    池子太浅正确答案根本进不了重排视野。
    为什么精排要连标题一起读：chunk 标题=原问题，几乎就是标准问法；只读正文时 reranker
    会把"正文像但没点题"的邻题压到 gold 前面（20937 @7 教训），拼上标题后误压消除。

    ★ bm25_pool>0 时（B1 复活赛）：**只补料、不投票**。BM25 命中只往候选池里加，
    不参与任何名次融合 —— 它加进来的每条都要跟别人一样过 reranker 才可能进前 8。
    详见 bm25_supplement 的注释（为什么不能像 B1 那样让它投票）。

    bm25_field 决定补料用哪份索引：默认 "title"（复活赛版，5 万篇、按标题去重），
    也可以传 "text"（B1 当年那份，22 万 chunk）—— 那是为了**分辨"改建在 title 上"
    和"只补料不投票"到底哪个才是提分的真正原因**：两个改动是一起上的，
    不分开量就只能说"这么改有用"，说不出"为什么有用"。说不出为什么，
    就没法判断它能不能推广到别的地方。测出来是给 `sweep_bm25_pool.py` 用的。

    返回平铺 dict 列表 [{id,score,title,text,source}, ...]，score 是 reranker 相关分(越高越相关)。
    id 会被下游 C1（context_builder.merge_siblings）用来判断两段在原文里相不相邻。
    """

    # 检索参数，内积、8个聚类
    search_params = {"metric_type": "IP", "params": {"nprobe": 8}}
    # 如果能转成 list 就转成 list，否则原样传进去（ hopefully it's already a numpy array Hopefully it works ）
    q = query_emb.tolist() if hasattr(query_emb, "tolist") else query_emb
    pool = {}   # id -> {id,title,text,source}：两路按 chunk id 去重合并
    for anns in ("vector", "title_vector"):
        # 连接数据库，搜索向量或标题向量
        res = client.search(collection_name=collection_name, data=[q],
                            anns_field=anns, search_params=search_params,
                            limit=recall, output_fields=["title", "text", "source"])
        # 遍历搜索结果
        for h in res[0]:
            # cid = id
            cid = h["id"]
            # 第一出现的id，记录到pool里
            if cid not in pool:
                ent = h["entity"]
                # id 必须一起带走：C1 的跨 chunk 拼接靠"id 差 1"判断两段在原文里相不相邻
                # （auto_id 连续发号，缺号 = 中间那块被去重删了，内容真缺一段 → 不能拼）
                pool[cid] = {"id": cid, "title": ent.get("title", ""), "text": ent.get("text", ""),
                             "source": ent.get("source", "")}
    # 记录完的pool一个有几条
    n_vec = len(pool)      # 给下面那句"BM25 净增了几条"用（补料到底有没有用的第一手证据）
    # 补料
    if bm25_pool > 0:
        # 用bm25检索数据库
        bm25_supplement(client, collection_name, query_text, bm25_pool, pool, field=bm25_field)
        # 打印补料结果
        if len(pool) > n_vec:
            print(f"[BM25补料/{bm25_field}] 候选池 {n_vec} → {len(pool)}"
                  f"（净增 {len(pool) - n_vec} 条）")
        # 一条没补上时不打印：索引缺失那种情况 load_bm25_index 已经留过痕（且整进程只报一次），
        # 而"向量池已经把 BM25 那几条都召回了"是正常且健康的结果，不值得每问一题刷一行。
    items = list(pool.items())
    if not items:
        return []
    if reranker is None:
        reranker = load_reranker()
    if include_title:
        pairs = [(query_text, ent["title"] + "\n" + ent["text"]) for _, ent in items]
    else:
        pairs = [(query_text, ent["text"]) for _, ent in items]
    # ★ C3：predict 本身也会失败（推理期 OOM 最常见），而原先**没有任何一处**接住它
    # —— 这里翻闩 + 留痕，然后原样抛出去，让调用方（rag_pipeline）走它既有的回退路。
    # 分工很清楚：**这里管"记住这次失败"**，**调用方管"接下来怎么办"**。
    try:
        raw = reranker.predict(pairs)                   # 每对 (提问,候选) 一个相关分
    except Exception as e:
        _mark_reranker_broken(e)
        raise
    scores = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    ranked = sorted(zip(items, scores), key=lambda t: t[1], reverse=True)[:top_k]
    return [{"score": float(sc), **ent} for (_, ent), sc in ranked]


if __name__ == "__main__":
    # 不删任何旧库：老库 ocean_knowledge 原样保留，随时可 A/B 对比。
    # 第一次跑(目标集合还不存在)会自动建新集合 + 空bank → 全量入库；
    # 之后重跑则用本库自己的 bank 做增量去重。切老/新库只改顶部 BUILD_TAG。
    print(f"[入库] 目标集合: {COLLECTION_NAME}    去重bank: {persist_bank_path.name}")

    #获取数据，将json数据改写成[docuemnt...]
    data_json = "./data/OceanInstruct-v0.2.json"
    process_docs = load_Json(data_json)

    # 先加载词嵌入模型，直接取它身上自带的 bge 分词器来数 token（口径与bge嵌入的512上限一致，不用再单独下qwen分词器）
    my_embedding = load_embedding()
    tokenizer = my_embedding[0].tokenizer

    #切分chunk
    split_docs = get_chunk(process_docs, tokenizer)

    #取出[document...]里的page_content
    texts = [doc.page_content for doc in split_docs]
    # 每个chunk对应的原问题文本（同一QA的兄弟chunk全都一样）
    titles = [doc.metadata["question"] for doc in split_docs]

    #获取内容词嵌入：每chunk嵌一次
    embs = get_batch_embedding(texts, my_embedding)
    #原问题向量：全库问题约5万条不重复，按"不重复的问题"只嵌一次，兄弟chunk复用，省下数小时的重复嵌入
    unique_titles = list(dict.fromkeys(titles))
    unique_title_embs = get_batch_embedding(unique_titles, my_embedding)
    q_emb_map = dict(zip(unique_titles, unique_title_embs))
    title_embs = [q_emb_map[t] for t in titles]  # 与chunks同序，下面insert按下标取即可
    #判断重复
    #读取本地向量bank
    load_vector_bank()

    #连接数据库（函数内部会按 COLLECTION_NAME 建集合/建索引并load，无需再手动load）
    client = init_milvus_lite()
    collection_name = COLLECTION_NAME

    # ============ 批量去重，替代原来逐条调 is_chunk_duplicate 的O(N²)写法 ============
    # 一次性把存量bank堆成矩阵；新向量分块做矩阵乘法，避免一次性算出超大的[N,M]相似度矩阵
    max_sims = np.full(len(embs), -1.0)
    if len(vec_list) > 0:
        bank_vecs = np.stack(vec_list, axis=0)        # [N, 512]
        BLOCK = 1000                                  # 分块大小，控制内存占用
        for start in range(0, len(embs), BLOCK):
            end = min(start + BLOCK, len(embs))
            # [N,512] @ [512,B] = [N,B]，每列是块内某个新chunk对全部存量向量的相似度
            block_sims = bank_vecs @ embs[start:end].T
            # max_sims[i] = 新chunk i 与所有存量向量的最大相似度
            max_sims[start:end] = block_sims.max(axis=0)

    # 收集真正需要入库的chunk下标
    keep_indices = []
    for i in range(len(embs)):
        md5 = get_text_md5(texts[i])
        # 第一层：md5文本完全重复
        if md5 in md5_set:
            continue
        # 第二层：向量语义高度相似
        if max_sims[i] >= SIM_THRESHOLD:
            continue
        # 不重复，进内存bank并标记入库
        vec_list.append(embs[i])
        md5_list.append(md5)
        md5_set.add(md5)
        keep_indices.append(i)

    # 一次性批量入库，避免逐条insert产生大量磁盘IO
    # if keep_indices:
    #     coll.insert([
    #         [texts[i] for i in keep_indices],
    #         [embs[i] for i in keep_indices],
    #         [split_docs[i].metadata["source"] for i in keep_indices],
    #         [split_docs[i].metadata["question"] for i in keep_indices],
    #     ])
    #     print(f"本次新增入库 {len(keep_indices)} 条chunk，跳过 {len(embs) - len(keep_indices)} 条重复")
    # else:
    #     print("没有新chunk需要入库")

    # 分开100条一批入库
    for start in range(0, len(keep_indices), 100):
        end = min(start + 100, len(keep_indices))
        batch_idx = keep_indices[start:end]

        batch_records = []
        for i in batch_idx:
            item = {
                "text": texts[i],
                "vector": embs[i].tolist(),  # MilvusClient需要list，numpy数组转list
                "title_vector": title_embs[i].tolist(),
                "source": split_docs[i].metadata["source"],
                "title": split_docs[i].metadata["question"]
            }
            batch_records.append(item)

        resp = client.insert(
            collection_name=collection_name,
            data=batch_records
        )
        print(f"本批次入库 {resp['insert_count']} 条，进度 {end}/{len(keep_indices)}")

    #持久化保存npz
    save_vector_bank()

    # 可选，强制milvus刷盘落盘
    client.flush(collection_name = collection_name)

    print("全部处理完成，向量bank已持久化保存")




















