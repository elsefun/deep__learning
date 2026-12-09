# main.py 第一行开始
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_ADAPTERS_PROBE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import time
import json
import re
from typing import Optional, Dict
import numpy as np
from pymilvus import MilvusClient
from ingest.OREantest import *
from core.context_builder import build_context, recall_for   # C1：跨 chunk 拼接 + 按块裁剪 + 溯源
from sentence_transformers import SentenceTransformer
from core import applog  # C3：运维日志。凡"退而求其次"的地方都要留痕（见各 except 注释）
import textwrap
# 用哪个库由 OREantest 顶部 BUILD_TAG 决定（上面的 from OREantest import * 已把 COLLECTION_NAME 带进来），
# 不在此重复定义，避免两处不一致。

# 模型上下文长度上限：模块级常量，web(import方式)与命令行(直接运行)共用，
# 超出上限会在 chat_prompt / rag_prompt 里逐轮裁剪
max_Qwen_allow = 8192

# C1：参考资料预算（字符）。组装时按【整块】裁就裁到这个数，rag_prompt 里再拿它兜底。
# 为什么本地只给 6000 而云端给 12000：本地引擎是"数 token"的，6000 字符 ≈ 4000 token，
# 加上 system 模板 + 历史，正好卡在 max_Qwen_allow=8192 以内；给大了会被下面的
# token 兜底循环再砍一刀 —— 那一刀是按比例切字符，会把块切碎，等于白做了按块裁剪。
# （C1-d 尺子实测：6000 能完整装下 7.4/8 份，3600 只够 6.6/8 份）
RAG_CONTEXT_BUDGET = 6000

device = "cuda" if torch.cuda.is_available() else "cpu"

# model_name = "F:\\deep learning__venv\\NLP\\lianshuo\\qwen2-1.5b-instruct"
model_name = "F:\\deep learning__venv\\Ocean_chat\\Qwen2.5-1.5b-Instruct"

#加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

#加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True
)

model.to(device)

def chat_prompt(prompt, history_msgs, memories="", profile="", files=""):
    """普通聊天的消息组装（与云端版同款 system 规则：直接答，不套 JSON 壳）。

    ★ 2026-09-19 拆掉 JSON 信封。原 system 是"只能输出一个合法JSON，必须带
    answer 和 tool_call 两个 key"。完整理由见 Ocean_RAG_online.chat_prompt ——
    一句话：tool_call 没人读（路由是单独一次调用）、流式显示会先把 `{"answer":"`
    打出来、JSON 写歪整个回答就废。
    ★ 2026-10-13（E3）：这条闲聊路**也要**注入长期记忆。原先"闲聊不传分析"的取舍理由是
    "分析是给检索看的"，对记忆不成立 —— 记忆里最值钱的一条（「我的显卡只有 4GB」）
    落到"推荐个本地模型"上时路由多半选 direct_answer。注入位置见下（输出格式行**之前**）。
    ⚠️ 与 Ocean_RAG_online.py 的同名函数必须**逐字一致**。
    """
    SYSTEM_PROMPT = {
        "role": "system",
        "content": textwrap.dedent(f"""
        依据历史信息回答用户的问题。
        {_profile_block(profile)}
        {_memory_block(memories)}
        {_files_block(files)}
        直接输出回答正文：纯文本，不要输出 JSON，不要输出解释、思考过程或开场白，也不要写 markdown 代码块。
        """)
    }
    # 聊天长度约束：先裁剪历史，再组装 messages（顺序不能反，否则返回的仍是超长内容）
    while True:
        temp_full_msg = [SYSTEM_PROMPT] + history_msgs + [{"role": "user", "content": prompt}]
        token_ids = tokenizer.apply_chat_template(temp_full_msg, tokenize=True, add_generation_prompt=True)
        total_input_token = len(token_ids)
        if total_input_token <= max_Qwen_allow:
            # 输入长度不超过Qwen最大允许长度，跳出循环
            break
        # 超过限制
        if len(history_msgs) >= 2:
            # 输入长度超过Qwen最大允许长度，需要裁剪
            # 裁剪策略：从记忆中删除最旧的一组对话，直到输入长度不超过Qwen最大允许长度
            history_msgs.pop(0)
            history_msgs.pop(0)
        else:
            # memory_list已经空了，不能再删，防止死循环
            break

    # 裁剪完成后才组装最终 messages
    messages = [
        SYSTEM_PROMPT,
        *history_msgs,
        {"role": "user", "content": prompt}
    ]
    return messages

def _intent_block(analysis: str) -> str:
    """把深度思考的分析拼成一段"意图"说明，给 rag_prompt 用。

    那两句限定是关键：分析是【决策时写的推测】，写在看到检索资料之前 ——
    所以它只能用来判断"该回答什么"，绝不能当知识来源。否则等于给模型开了一条
    绕过参考资料直接编的通道，正好跟反幻觉的提示词打架。
    """
    if not analysis:
        return ""
    return ("\n    用户提问的意图（只用来判断该回答什么。【不是】知识来源，"
            "不许当资料引用，也不许当成事实）：\n    "
            + analysis.replace("\n", "\n    ") + "\n")


def _memory_block(memories: str) -> str:
    """把召回的记忆拼成一段"已知背景"（E3 第一次读长期记忆）。空 → 空串，跟 _intent_block 同款。

    那几句限定是这一段的**全部意义**（完整理由见 Ocean_RAG_online._memory_block）：
      ① "用户以前说过的话，只作参考" —— 它是背景，不是知识来源（防绕过参考资料编造）；
      ② "与参考资料冲突时以参考资料为准" —— 铁律【知识库资料 > 记忆 > 模型自己】；
      ③ "与本次问题无关就直接无视" —— 记忆是无条件注入的，多数轮次里跟当前问题无关。
    ⚠️ 与 Ocean_RAG_online.py 的同名函数必须**逐字一致**（test_agent_plumbing 有漂移守卫）。
    """
    if not memories:
        return ""
    return ("\n    关于用户的已知背景（用户以前说过的话，只作参考。【不是】知识来源，"
            "不许当资料引用；与参考资料冲突时以参考资料为准；与本次问题无关就直接无视）：\n    "
            + memories.replace("\n", "\n    ") + "\n")


def _profile_block(profile: str) -> str:
    """把**用户画像**拼成一段"已知背景"（F 阶段）。空 → 空串，跟 _intent_block / _memory_block 同款。

    那几句限定是这一段的**全部意义**（完整理由见 Ocean_RAG_online._profile_block）：
      ① "只作参考。【不是】知识来源，不许当资料引用" —— 防它变成绕过参考资料编造的通道；
      ② "与用户**本轮亲口说的话**冲突时以**本轮**为准" —— ★ 画像独有的一条：
         它的抽取时机（离开会话 / 攒够几轮）决定了它天生**落后于**用户这一刻说的话；
      ③ "与本次问题无关就直接无视" —— 画像**无条件注入**，跟当前问题多半无关。
    ⚠️ 与 Ocean_RAG_online.py 的同名函数必须**逐字一致**（test_agent_plumbing 有漂移守卫）。
    """
    if not profile:
        return ""
    return ("\n    关于用户的画像（用户是谁、偏好什么，只作参考。【不是】知识来源，"
            "不许当资料引用；与用户本轮亲口说的话冲突时以本轮为准；"
            "与本次问题无关就直接无视）：\n    "
            + profile.replace("\n", "\n    ") + "\n")


def _files_block(files: str) -> str:
    """把「用户上传的文件」卡片拼成一段。空 → 空串，跟前面几个 block 同款。

    位置在记忆**之后**、参考资料**之前**：文件是用户自己递来的**事实**，
    比"记忆"和"画像"硬（那两样可能过时），但它**不是**知识库资料 ——
    所以单独成块，不并进"参考资料"，否则模型会拿文件内容去引用「资料1」。

    ⚠️ 与另一个引擎的同名函数必须**逐字一致**（test_agent_plumbing 有漂移守卫）。
    """
    if not files:
        return ""
    return ("\n    用户这次上传的文件（这是【用户自己提供的数据】，是事实来源，"
            "回答关于它的问题时以它为准；它不是知识库资料，不要称它为「资料」）：\n    "
            + files.replace("\n", "\n    ") + "\n")


def rag_prompt(prompt, rag_context, history_msgs=None, analysis="", memories="", profile="", files=""):
    # 3.构造prompt（沿用你RAG第二轮的system提示）
    # 历史也一起带上：以前这个函数压根不收历史，于是出现"路由看得懂追问、
    # 生成回答却看不懂"的两套上下文 —— 追问"那它的深度呢"就答偏。
    # 先复制一份历史再动：pop 会改到调用方传进来的列表（跟 JS 里 splice 那个坑同源）
    history = [dict(m) for m in (history_msgs or []) if isinstance(m, dict)]
    # 参考资料是纯文本，先做字符级粗截，避免上下文超长。
    # C1 之后这道截**基本不会触发**了：资料在 build_context 里已经按【整块】裁到
    # RAG_CONTEXT_BUDGET 以内（6000）。留着它是最后一道防线 —— 万一将来有谁
    # 绕过 build_context 直接塞一段超长 context 进来，这里还能兜住。
    # ⚠️ 它是字符硬截，会切碎块；正常路径不该走到这儿。
    if len(rag_context) > RAG_CONTEXT_BUDGET:
        rag_context = rag_context[:RAG_CONTEXT_BUDGET]

    def build(rc):
        # 每次都要基于最新的 rc 重新生成 system 内容（f-string 在调用时才插值）
        # 顺序有讲究：规则 → 意图 → 画像 → 记忆 → 参考资料 → 输出格式。
        # 意图放资料前面（先知道该回答什么再读资料）；输出格式留最后
        # （模型对最后读到的那条服从性最强，"到底输出什么"最不能松）。
        # ★ E3 记忆夹在意图和资料之间：它跟意图一样是"背景/需求"，不是资料 ——
        #   放资料后面会被当成第二份资料（模型拿它当事实答），放最前面会跟规则抢位置。
        # ★ F 画像夹在意图和记忆之间：两者都是"背景"，但画像**更稳**（记忆是"某次说过的
        #   一句话"，画像是"这个人是谁"）。稳的放前面。完整理由见 Ocean_RAG_online 同款注释。
        # ⚠️ 拆掉 JSON 信封之后（见下）松掉的后果见 Ocean_RAG_online 的同款注释。
        # ★ C2 第二版（2026-09-15）：跟 Ocean_RAG_online.rag_prompt **逐字一致** ——
        #   两条路必须说同一套话，否则"线上表现"就取决于引擎开关了。
        #   完整理由（两个版本的来龙去脉 + 成败标准）见那边的注释，这里只记一句：
        #   第 3 条治"重复"，前半截"要点一个都不能少"是**防它被过度执行**的配对约束。
        # ★ 2026-09-19：最后那行从"输出格式必须是JSON"改成"直接输出正文"（拆信封）。
        #   三条理由见 Ocean_RAG_online.rag_prompt 里的同款注释。
        return {"role": "system", "content": f"""你是海洋知识库助手。严格依据参考资料回答用户问题，四条铁律：
    1. 资料里讲到的要点都要讲到 —— 不要只答一部分就收尾。
    2. 资料里没有的一个字都不要加 —— 禁止编造公式、数字和事实。
    3. 每件事只说一遍 —— 要点一个都不能少，但**一个要点只讲一次**：不要换个说法再讲一遍，
       不要写"综上所述/总而言之"这类总结句，不要写开场白和客套话，直接进正题。
    4. 资料里完全没有这个问题答案时，才如实说"资料里没有"。
    {_intent_block(analysis)}
    {_profile_block(profile)}
    {_memory_block(memories)}
    {_files_block(files)}
    参考资料：
    {rc}
    直接输出回答正文：纯文本，不要套 JSON，不要 markdown 代码块，不要写"回答："这种前缀。
    """}

    def assemble(rc):
        return [build(rc), *history, {"role": "user", "content": prompt}]

    messages = assemble(rag_context)
    # 兜底：超长就先成对丢最老的一轮历史，历史丢光了再按比例裁参考资料
    # （顺序不能反：历史对"照资料回答"最不重要，资料才是这条路的命根子）
    while True:
        token_ids = tokenizer.apply_chat_template(messages, tokenize=True,
                                                  add_generation_prompt=True)
        if len(token_ids) <= max_Qwen_allow:
            # 输入长度不超过Qwen最大允许长度，跳出循环
            break
        if len(history) >= 2:
            history.pop(0)
            history.pop(0)
            messages = assemble(rag_context)
        elif len(rag_context) > 600:
            # 裁掉约40%再试（最低保留600字符，防止死循环）
            rag_context = rag_context[:max(600, int(len(rag_context) * 0.6))]
            messages = assemble(rag_context)
        else:
            break        # 历史丢光、资料也到地板了还超 → 认了，别死循环

    return messages


def chat(messages, temperature=0.7, max_tokens=1024):
    """把 messages 交给本地 Qwen 生成，返回原始文本（不带 prompt 部分）。

    故意留两个可选参数，因为"聊天"和"路由"要的是两种调用：
      - 聊天生成：temperature=0.7（有随机度）、max_tokens=1024（放开写）
      - 工具路由：temperature=0（贪心，每次同一种选法，可复现）、max_tokens=200（只吐一行 JSON）
    注意：原来分类器那句 chat(msgs) 要生成到 1024 token 才停，现在路由只给 200，快很多。
    """
    # SYSTEM_PROMPT = {
    #     "role": "system",
    #     "content": textwrap.dedent("""
    #     你必须严格遵守下面规则，**只输出一个合法JSON字符串，绝对不能输出自然语言、解释、思考。**
    #     ⚠️重要：JSON必须同时包含两个key：answer 和 tool_call，**绝对不允许省略tool_call字段，即使它的值是空字符串也要写出来。**
    #
    #     规则：
    #     1. 如果提问属于海洋相关领域知识：禁止直接回答，answer填空，tool_call填写 search_knowledge:查询词。
    #     2. 如果提问不属于海洋相关问题：不要调用任何工具，tool_call必须填写空字符串""，answer填写你的回答。
    #
    #     - answer：不需要工具，填写回答；需要调用工具，填空字符串 ""
    #     - tool_call：不需要工具填空字符串 ""；调用工具格式固定 search_knowledge:你的查询关键词
    #
    #     【正确示例1，普通无关问题，不需要工具】
    #     {"answer":"我是AI助手，可以为你解答问题。","tool_call":""}
    #
    #     【正确示例2，海洋知识，必须调用工具】
    #     {"answer":"","tool_call":"search_knowledge:海水的颜色"}
    #
    #     【错误！禁止这样做：非海洋问题也调用工具】
    #     {"answer":"我是AI助手","tool_call":"search_knowledge:我是谁"}
    #
    #     你的输出只能是JSON，不要任何其他字符。
    #     """)
    # }
    # messages = [
    #     SYSTEM_PROMPT,
    #     *history_msgs,
    #     {"role": "user", "content": prompt}
    # ]

    # 套用Qwen官方对话模板
    text = tokenizer.apply_chat_template(
        messages,         #对话模版
        tokenize=False,         #是否要返回token_id
        add_generation_prompt=True         #是否要添加生成提示,也就是在最后加上：轮到模型输出了
    )
    # print("text:",text)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)      #将提示字符串整体输入到分词器直接分词
    # print("model_inputs:",model_inputs)
    # temperature=0 走贪心解码（HF 不允许 temperature=0，所以把 do_sample 关掉）；
    # 只要不传 temperature，这里的行为和以前一模一样。
    gen_kwargs = {"max_new_tokens": max_tokens}      #最大生成长度
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)   #采样生成，回答有多样性
    else:
        gen_kwargs.update(do_sample=False)           #贪心，每次同一个答案

    generated_ids = model.generate(
        **model_inputs,         #模型输入，解包分词后的结果
        **gen_kwargs

    )
    # print("generated_ids:",generated_ids)
    # 去掉输入prompt部分，只保留新生成的
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def chat_stream(messages, temperature=0.7, max_tokens=1024):
    """本地引擎的流式版：还没实现（故意留个明确的坑，不是忘了写）。

    签名跟云端版一模一样，是为了让 main_web 只管调 —— 云端能流就真流，
    本地流不了就抛这个异常，网页端收到后自动退回"整页提交"的老路（老路没坏）。

    为什么不硬写一个：本地要流式得用 TextIteratorStreamer + 另起一个线程跑
    model.generate。麻烦的不是发出去，是收尾 —— 线程那头一旦抛异常而没人调
    streamer.end()，主线程的 for 循环会【永远等下去】，整个服务就卡死在那了。
    这种代码必须当场拿显卡验一遍才敢给，所以先空着，等你要用本地引擎的时候
    我们一起把它写掉、一起验。
    """
    raise NotImplementedError("本地引擎还没做流式输出，网页端会自动退回整页提交")


# 这个引擎支不支持"边生成边吐"？—— 网页端在**开工之前**问一次（见 main_web.chat_stream_endpoint）。
#
# 为什么要有这个声明，而不是等 chat_stream 抛了再说：
#   流式那条路一旦开了工，路由卡、资料卡就已经发到浏览器了。这时候才发现
#   "哦原来流不了"，用户看到的半截东西要收回来，模型调用还白跑一轮。
#   声明放在模块级 = 一眼看得到"本地这条路现在是什么状态"。
# ⚠️ 它是**声明**，不是保证 —— chat_stream 该抛还是抛（caller 的 try 里还兜着）。
#    test_agent_plumbing.py 同时验"声明"和"实现"（本地那份函数体里必须有
#    NotImplementedError），免得哪天实现好了忘了翻这个开关、或者反过来。
STREAM_OK = False


def parse_model_json_output(raw_output: str) -> Optional[Dict]:
    """
    从大模型原始输出字符串中提取并解析JSON
    :param raw_output: 模型generate返回的原始字符串，可能带多余换行、注释、前后废话
    :return: 解析成功返回python字典；解析失败返回None
    """
    # re.DOTALL 让 . 符号可以匹配换行符，JSON内部有换行也可以抓到
    # 正则抓取最外层一对 { ... }
    match = re.search(r"\{.*\}", raw_output, re.DOTALL)
    if not match:
        # 没有找到大括号，直接返回None
        # ★ C3：**返回值不变（仍是 None），但不再无声。** 这是本函数第三次改形状时
        # 唯一坚持的一条：调用方的兜底要照常继续（它靠 None 判断），
        # 缺的只是"有人知道这件事发生了"。留痕时必须把**原始输出**截一段带上 ——
        # "解析失败"四个字没用，得看见模型当时到底吐了什么，才知道是不是提示词的问题。
        # ⚠️ 这段输出可能很长也可能带换行，截 300 字守住日志体积。
        applog.log_degraded("模型输出里找不到 JSON（路由/工具参数解析失败 → 走兜底）",
                            repr(raw_output[:300]))
        return None

    json_snippet = match.group(0)
    try:
        # json字符串 → Python字典对象
        result_dict = json.loads(json_snippet)
        return result_dict
    except json.JSONDecodeError as e:
        # JSON语法错误，例如引号缺失、逗号错、转义错误，返回None
        applog.log_degraded(f"模型输出里那段 JSON 语法有错（{e}）→ 走兜底",
                            repr(json_snippet[:300]))
        return None

#查询向量库方法
def rag_search(client:MilvusClient, query_emb_np:np.ndarray, query_text:str, top_k=8):
    """
    RAG向量检索（B2 rerank + C1 拼接版）：
      B2：content + question 双路各召回一批合成候选池，bge-reranker-v2-m3 读
          "提问 + (标题+正文)" 精排；
      C1：把"同一道题 + 原文相邻"的块拼成一份完整资料，按块裁到预算内，
          溯源标原问题（title）而不是文件路径。
    :param client: MilvusClient实例
    :param query_emb_np: 用户问题embedding，numpy数组 shape=(512,)
    :param query_text: 用户问题的原文（rerank 打分必须把提问文字拼给模型看）
    :param top_k: 要几**份**资料。C1 之后语义变了：以前是"几条 chunk"，
                  现在是"几份不同资料"（一份可能由原文相邻的好几块拼成）
    :return: 拼接好的参考上下文字符串
    """
    # C1：先按"够拼出 top_k 份"的深度召回。为什么要把召回条数放大 ——
    # 实测约 4 条候选才拼得出 1 份资料（碎片率是题目本身的性质，不是检索不准），
    # 而且**放大召回条数不花额外时间**：精排对整个池子一次算完，最后切几刀都一样。
    recall_n = recall_for(top_k)
    # rerank_search 在 OREantest 里定义（from OREantest import * 已带入）：双路召回 + 精排，返回平铺chunk字典列表
    try:
        # bm25_pool：B1 复活赛。BM25 只补料不投票，挤不掉谁（难题集实测 all@8 80%→100%）。
        # 三处调用点（本处 / main_web.rag_pipeline / Ocean_RAG_online.rag_search）取值一致，
        # 检索行为必须处处相同 —— 否则"网页上答得对、命令行答得错"会成为一个查不出的问题。
        hits = rerank_search(client, COLLECTION_NAME, query_emb_np, query_text, top_k=recall_n,
                             bm25_pool=BM25_POOL_PROD)
    except Exception as e:
        # 兜底：reranker 加载/推理失败（如显存不足）时回退 A5 双路 RRF，不中断问答
        # each_k 要跟主路一样放大：默认 each_k=8 会让回退路的池子（≤16 条）装不下 top_k 份资料
        # ★ C3：和 main_web.rag_pipeline 里那处是**孪生代码**（第三处），一并留痕。
        print(f"[rag_search] rerank 失败，回退双路 RRF：{e}")
        applog.log_degraded("rerank 失败 → 回退双路 RRF（检索质量 hit@1 96%→76%）", repr(e))
        hits = rrf_search(client, COLLECTION_NAME, query_emb_np, top_k=recall_n, each_k=recall_n)

    # C1：拼接 → 取前 top_k 份 → 按块裁到预算内（放不下整块就整块丢，绝不切碎）
    built = build_context(hits, top_n=top_k, budget=RAG_CONTEXT_BUDGET)
    return built["context"]



# 测试对话
if __name__ == "__main__":

    my_embedding = load_embedding()
    client = init_milvus_lite()

    # 用户最大获取长度为1024（max_Qwen_allow 已在模块级定义，这里不重复）
    max_user_get = 1024
    # 设置系统提示
    SYSTEM_PROMPT_chat = {
        "role": "system",
        "content": textwrap.dedent("""
        你必须严格遵守下面规则，**只输出一个合法JSON字符串，绝对不能输出自然语言、解释、思考。**
        ⚠️重要：JSON必须同时包含两个key：answer 和 tool_call，**绝对不允许省略tool_call字段，即使它的值是空字符串也要写出来。**

        规则：
        1. 如果提问属于海洋相关领域知识：禁止直接回答，answer填空，tool_call填写 search_knowledge:查询词。
        2. 如果提问不属于海洋相关问题：不要调用任何工具，tool_call必须填写空字符串""，answer填写你的回答。

        - answer：不需要工具，填写回答；需要调用工具，填空字符串 ""
        - tool_call：不需要工具填空字符串 ""；调用工具格式固定 search_knowledge:你的查询关键词

        【正确示例1，普通无关问题，不需要工具】
        {"answer":"我是AI助手，可以为你解答问题。","tool_call":""}

        【正确示例2，海洋知识，必须调用工具】
        {"answer":"","tool_call":"search_knowledge:海水的颜色"}

        【错误！禁止这样做：非海洋问题也调用工具】
        {"answer":"我是AI助手","tool_call":"search_knowledge:我是谁"}

        你的输出只能是JSON，不要任何其他字符。
        """)
    }

    #列表套字典存储记忆
    memory_list = []
    while True:
        user_input = input("请输入你的问题：")
        if user_input in ["exit", "quit"]:
            break

        # ==========【外层：提问之前，动态裁剪 memory_list】==========
        while True:
            temp_full_msg = [SYSTEM_PROMPT_chat] + memory_list + [{"role": "user", "content": user_input}]
            token_ids = tokenizer.apply_chat_template(temp_full_msg, tokenize=True, add_generation_prompt=True)
            total_input_token = len(token_ids)
            if total_input_token <= max_Qwen_allow:
                # 输入长度不超过Qwen最大允许长度，跳出循环
                break
            #超过限制
            if len(memory_list) >= 2:
                # 输入长度超过Qwen最大允许长度，需要裁剪
                # 裁剪策略：从记忆中删除最旧的一组对话，直到输入长度不超过Qwen最大允许长度
                memory_list.pop(0)
                memory_list.pop(0)
            else:
                # memory_list已经空了，不能再删，防止死循环
                break

        # ★ 2026-09-19：这一行原先调的是 `chat_prompt(...)`。但 chat_prompt 是**生产**
        #   那条"闲聊"路的提示词，拆信封之后它不再要求 JSON 了；而这个命令行 demo 的
        #   round-1 是**另一套协议** —— "一次调用里同时给出回答和 tool_call"，跟生产
        #   那套"路由单独一次调用"（main_web.TOOLS）完全不是一回事。
        #   所以这里改用 demo 自己的 SYSTEM_PROMPT_chat：它本来就在上面定义着，
        #   可原先**只被下面那个算 token 的循环用到**，真正发给模型的却是 chat_prompt ——
        #   两套提示词各走各的（跟 C1"两份实现必然漂移"是同一类毛病）。
        ans = chat([SYSTEM_PROMPT_chat] + memory_list
                   + [{"role": "user", "content": user_input}])
        print("模型的第一次输出:", ans)

        #捕获ans
        parsed_output = parse_model_json_output(ans)
        print("模型的第一次输出被解析为json格式:", parsed_output)

        if parsed_output is not None:
            # 解析成功，获取answer和tool_command
            answer_text = parsed_output.get("answer", "")
            tool_command = parsed_output.get("tool_call", "")



            # 判断问题是否属于海洋相关领域知识
            ocean_keywords = {"海", "洋", "珊瑚", "赤潮", "潮汐", "海水", "洋流", "海域"}
            # 只要包含一个关键词，就判断为海洋相关问题
            is_ocean_question = any(k in user_input for k in ocean_keywords)

            # 如果是海洋相关问题，强制发起知识库检索
            if is_ocean_question:
                # 如果没有返回工具调用，强制发起知识库检索
                if tool_command.strip() == "":
                    print("🔁兜底：海洋问题强制发起知识库检索")
                    print("正在查询相关资料...")
                    tool_command = f"search_knowledge:{user_input}"
            # 不是海洋相关问题
            else:
                # 如果不是海洋相关问题，也返回了工具调用，清除错误的工具调用
                if tool_command.strip() != "":
                    print("🔁兜底：非海洋问题，清除错误的工具调用")
                    tool_command = ""

            # 判断工具调用指令
            if tool_command.strip() != "":
                # 打印回答内容
                # for token in answer_text:
                #     print(token, end="", flush=True)
                #     time.sleep(0.1)
                print(f"🧰执行工具调用：{tool_command}")
                # split拆分工具指令 search_knowledge:查询词
                try:
                    tool_name, search_query = tool_command.split(":", 1)
                except ValueError:
                    # 防止模型输出格式错乱没有冒号，降级
                    print("⚠️工具指令解析失败，直接使用原用户问题作为检索词")
                    tool_name = "search_knowledge"
                    search_query = user_input
                # 判断是什么工具
                if tool_name == "search_knowledge":
                    #把查询语句向量化
                    get_embs = get_embedding(search_query, my_embedding)
                    try:
                       rag_context = rag_search(client, get_embs, search_query, top_k=4)
                    except Exception as e:
                        # ★★ C3：本文件最危险的一处静默降级，原样是
                        #        rag_context = "【知识库检索出错】"
                        #
                        # 为什么危险：这串东西待会儿会被塞进
                        #   ① user_content_round2 的"参考知识库资料："
                        #   ② system_prompt 的"参考资料："
                        # 而 system 里还写着"**严格依据参考资料**回答用户问题"。
                        # 于是模型乖乖照办 —— 它把"【知识库检索出错】"当成一份资料，
                        # 然后**用户看到的是一个长得完全正常的答案**：
                        # 没有报错、没有提示，只是内容跟知识库毫无关系（它只能靠自己编）。
                        # 这是"降级伪装成正常"的教科书案例：故障(检索挂了)、
                        # 后果(答案没有依据)、用户(看不见) 三者被一行占位串串在一起。
                        #
                        # 现在的形状：**明确告诉模型"检索没成功"**，并且给它一条出路
                        # （如实说没查到），同时 log_degraded 留痕。
                        # 注意它仍然是一个"喂给模型的字符串"—— 这是我们唯一能控制的地方，
                        # 因为这条路没有工具可以用来问用户。
                        print(f"Error during rag_search: {e}")
                        applog.log_degraded(
                            "检索失败 → 这一轮没有参考资料（答案只能凭模型自身知识，无依据）",
                            repr(e))
                        rag_context = ("【提示：知识库检索这次没有成功，"
                                       "下面没有任何参考资料。请如实告诉用户"
                                       "「这次没能查到资料」，不要凭记忆编造内容。】")

                    # 兜底：检索无结果（注意：上面那条"检索失败"的提示串也会走到这里
                    # 的判空 —— 它是非空的，所以不会被下面的"没找到资料"覆盖掉，这是对的）
                    if not rag_context.strip():
                        rag_context = "【知识库没有找到相关资料】"
                        applog.log_degraded("检索返回空结果 → 这一轮没有参考资料")

                    # --------构造第二轮messages，带上知识库参考资料--------
                    # ★ 2026-09-19：这里原先还定义了一个 `system_prompt` 变量，带着
                    #   "输出格式必须是JSON"那行 —— 但它**从来没被用过**（下面组装
                    #   temp_full_msg 用的是 SYSTEM_PROMPT_chat，真正发给模型的又是
                    #   rag_prompt 自己拼的 system）。删掉它，顺便把"哪里还留着旧协议"
                    #   这件事收干净：留着的话，以后 grep tool_call 会一直误报。
                    user_content_round2 = f"""
                    参考知识库资料：
                    {rag_context}
                    用户问题：{user_input}
                    请严格根据参考资料回答用户。
                    """
                    while True:
                        temp_full_msg = [SYSTEM_PROMPT_chat] + [] + [{"role": "user", "content": user_content_round2}]
                        token_ids = tokenizer.apply_chat_template(temp_full_msg, tokenize=True,
                                                                  add_generation_prompt=True)
                        total_input_token = len(token_ids)
                        if total_input_token <= max_Qwen_allow:
                            # 输入长度不超过Qwen最大允许长度，跳出循环
                            break
                        # 超过限制
                        else:
                            rag_context = rag_context[:3600]
                            break

                    ans_round2 = chat(rag_prompt(user_content_round2, rag_context))

                    # ★ 2026-09-19：拆掉 JSON 信封之后，**"解析"这一步没有了**。
                    #   原先这里是一段挺讲究的兜底（C3 加的）：解析失败时拒绝悄悄沿用
                    #   round-1 那个"根本没看过资料"的答案，宁可显式报"这次没答上来"。
                    #   那个兜底连同它防的 bug 一起消失了 —— 因为**能失败的那个环节没有了**。
                    #   这是拆信封最实在的收益：少一个会失败的地方，就少一段为它写的兜底。
                    answer_text = ans_round2.strip()
                    tool_command = ""

            for token in answer_text:
                print(token, end="", flush=True)
                # time.sleep(0.1)
            print("\n")
            print("工具调用指令：", tool_command)
            memory_list.append({"role": "assistant", "content": answer_text})

        else:
            # 兜底降级：解析崩坏，直接把原始文本返回给用户
            print("解析失败，原始输出：", ans)
            memory_list.append({"role": "assistant", "content": ans})

        memory_list.append({"role": "user", "content": user_input})
