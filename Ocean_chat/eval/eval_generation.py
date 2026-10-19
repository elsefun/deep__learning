# -*- coding: utf-8 -*-
"""
eval_generation.py —— 生成侧尺子（C2 之前必须有的那一把）。

【为什么需要它】
前面两把尺子都量不到这里：
  · eval_retrieval.py 量“检索对不对”（gold 进没进前 8）—— C1/C2 一个字都不改检索结果
  · eval_context.py   量“喂进去的那锅料”（几份 / 每份几块 / 多少字）
                       —— 但那只是**代理指标**：资料更全 ≠ 回答更准
C1 落地后能说的是“资料更全了”，说不了“回答更准了”。这句只能由本尺子回答。

【它怎么回答：靠对照，不是靠单组数字】
只跑一组是没有意义的 —— 拿到 faithfulness=0.87，你怎么知道 0.87 是好是坏？
所以每题跑两遍，**只差一个开关**：
    merge   = 拼接（现在线上的行为）
    nomerge = 不拼接（build_context(join=False)：还是切 8 份，但每份只留最靠前那 1 块）
两组的差值，就是“C1 到底有没有用”。

⚠️ **nomerge 是偏保守的对照**，要知道它保守在哪：
    C1 之前线上真正跑的是“精排前 8 条 chunk 直接喂”，那 8 条里 47% 是同一道题的另一段
    → 实际只有约 **4.24 道不同的题**。而 nomerge 去重后是 **8 道题**、每道给开头一块。
    也就是说 nomerge **比真·旧行为还好一些**。所以测出来的差值只会**低估** C1 的收益，
    不会高估 —— 这样下结论是安全的（说“没用”时更可信，说“有用”时实际更强）。

【量什么】
  免费层（不用裁判，纯算）：
    gold_full —— 这道题在库里一共 N 块，**最终喂进 prompt 的有几块**（几块 / N）。
                 这个数直接回答“每份只拼到 2.46 块，到底缺了多少”。
  裁判层（DeepSeek 打分）：
    faith     —— faithfulness：逐句回资料里找依据，找不着的句子算“幻觉”
    relevancy —— 有没有答到点上（答非所问 / 拒答 / 通篇空话都算 no）
    coverage  —— **覆盖度**：标准答案里抽 5 个要点，回答讲到了几个（几个 / 5）

【⚠️ 为什么光有 faith 不够 —— 它奖励“少说话”】
faith 是个**比例**（有依据的句子 ÷ 总句子数）。那么：

    回答甲：15 句，其中 4 句在编造         → faith = 11/15 = 73.3%
    回答乙： 1 句，一个字没编，但啥也没答   → faith =  1/1  = 100.0%

**faith 判乙比甲好** —— 可乙是个敷衍。首轮全量跑分里真抓到了两例：
idx=32932 merge 组编造 4 句 / 答 485 字 → faith=0.733；
nomerge 组编造 0 句 / 只答 84 字 → faith=1.000。这是 Goodhart 定律的现场：
**指标一旦变成目标，就不再是好指标**。
所以补一个 coverage：它拿**标准答案**当分母，答得少就覆盖得少，敷衍立刻显形。
两个指标要合起来读：
    faith 低            → 在编造（危险）
    faith 高 + 覆盖低   → 在敷衍（没用，但至少没撒谎）

【覆盖度怎么算：要点必须“每题抽一次，两组共用”】
    标准答案完整原文（kb[idx]["conversations"][1]["value"]）
            ↓ 裁判抽要点（**每题只抽这一次**）
      [要点1, 要点2, 要点3, 要点4, 要点5]
            ↓ 裁判逐条问：这份回答说到了吗（两组各问一次）
       覆盖 3 条 / 共 5 条   →   覆盖度 = 60%

⚠️ 要点清单**绝不能两组各抽一次** —— 那样两组的要点条数、要点内容都不一样，
分母不同、题目不同，两个数字就**不可比**了，差值全是噪声。
这跟 gold_blocks_kept 那个坑是同一类：**指标本身要对处理敏感、对噪声不敏感**。

【它为什么能看见 C1】
资料的完整度（gold_full）已经是 100% 了。那就分两种情况：
  · 覆盖度**还是低** → 资料给全了但模型没用上 → 这是 **C2 提示词**要解决的问题
  · 覆盖度**跟着涨了** → C1 的效果一路传导到了回答上
不管哪种，它都比 faith 更能回答“C1 到底有没有用”。

【⚠️ 裁判和被试是同一个模型（都是 DeepSeek）】
这叫做 self-preference bias：它会倾向给自己写的答案打高分。三条缓解，别删：
  1. **主要信 faith** —— “这句话在不在资料里”是**有据可查的事实题**，
     比“答得好不好”这种品味题客观得多，同源偏差主要污染后者。
  2. 裁判提示词里**绝不出现“这是谁写的”**。
  3. `selftest` 会喂它几道**陷阱题**：照抄的必须判满分、编数字的必须判低。
     **裁判要是连陷阱都识别不出来，它打的所有分都不算数** ——
     跟 context_builder.py 那一堆离线自检是同一个道理。

【⚠️ 尺子没有自己另写一份检索/组装逻辑】
检索走 main_web 里那几行（import 真生产模块），组装走 context_builder.build_context。
唯一的差异是：本脚本把这几步**编排**在一起，而线上是 rag_pipeline 在编排。
所以开跑前会做一次 `check_composition()` —— 拿真 rag_pipeline 和本脚本的编排对答案，
对不上会大声警告（编排漂移了，尺子的数字就不再代表线上）。

【跑法】在 Ocean_chat 目录下（跑的时候**别同时开网页**，Milvus-Lite 会抢锁）
    ../venv/Scripts/python.exe eval_generation.py selftest   # 先跑这个！只调裁判，9 次调用
    ../venv/Scripts/python.exe eval_generation.py 3          # 冒烟：只跑前 3 题
    ../venv/Scripts/python.exe eval_generation.py            # 全量 25 题 × 2 组

【调用量】全量 ≈ 25 题 ×（1 抽要点 + 2 组 ×（1 生成 + 3 次裁判））≈ 225 次调用，15~25 分钟。
【落地】eval_result_generation.csv（一行 = 一题一组），**边跑边写**，中途挂掉不丢已有结果。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 纯离线：绝不联网 HuggingFace

import csv
import io
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
EVAL_SET = HERE / "eval" / "eval_set.jsonl"
KB_JSON = HERE / "data" / "OceanInstruct-v0.2.json"
OUT_CSV = HERE / "eval" / "eval_result_generation.csv"

TOP_K = 8                                  # 要几份资料（跟线上路由默认值一致）
ARMS = [("merge", True), ("nomerge", False)]   # 对照组：拼接 vs 不拼接
JUDGE_TEMP = 0                             # 裁判必须确定性：temperature=0，同输入同输出
JUDGE_MAX_TOKENS = 2000
GEN_TEMP = 0.3                             # 生成尽量稳（线上是 0.7；尺子要可复现）
JUDGE_GAP_WARN = 3                         # 本地分句数 vs 裁判判句数，差 ≥ 几句才记 warning
#   为什么不是“差 1 句就报”：首轮全量 50 次里有 16 次报警，**大部分是我自己分句不准的假警报**
#   （裁判会把长句拆开、把并列短句合并，差 1~2 句是正常的），把真警报淹了。
#   放宽到 3 句只报“大差”，并且在 summarize 里报一个总数 —— 一条汇总数字比 16 行噪声有用。
COVER_HIGH = 0.75                          # 覆盖度自检：抽到 3/4 条以上要点算“讲全了”
COVER_LOW = 0.40                           # 抽到 2/5 条以下算“在敷衍”
RED_HIGH = 0.30                            # 冗余度自检：换着说法重复同一件事，至少该判到几
RED_LOW = 0.26                             # 分点列举各讲各的：最多允许 4 句里被误判 1 句（1/4=0.25）
RED_BOUND = (0.20, 0.45)                   # 边界题（1/4 句是总结）：该判在 20%~45% 之间

# ★ 生产模块。`import main_web` 会顺带做三件事：建 Milvus-Lite 连接、加载 bge、打印一行引擎横幅。
#   这三件都是**跑全量**本来就需要的（除了那行横幅），所以用真生产模块最不容易漂。
#   ⚠️ 但它**不是懒加载的**，谁 import 它谁就连库（见下面 _web 的说明）。
from engines import Ocean_RAG_online as cloud  # 生成 + 裁判都走它（用户选定：被测引擎 = 云端）
from core.context_builder import build_context
from eval.eval_retrieval import text_similarity, RELAX_SIM   # 复用“两道题是不是同一道”的判据
from core import applog  # 降级留痕（照 C3 的规矩）

_web = None
def web():
    """按需 import main_web（第一次调用时才连 Milvus / 加载 bge），之后走 sys.modules 缓存。

    ★ 为什么改成懒加载（2026-09-15）：`main_web` 在 **import 的那一刻**就去建 Milvus-Lite 连接，
       而 Milvus-Lite 是**单进程独占锁**的（"跑的时候别同时开网页"说的就是它）。
       结果：`selftest`（纯 API，一个数据库字段都不碰）和 `rejudge`（只读旧 CSV 重打分）
       **网页开着时就完全跑不起来** —— 偏偏"改完裁判想先自检一下"正是最想跑它的时刻，
       今天就是这么撞上的。分开之后：**自检/回填随时能跑，只有全量才需要独占库**。

    ⚠️ 用法上有个前提：本模块里只有 4 处用到它（retrieve / generate / count_gold_blocks /
       check_composition），都是**跑全量才会走到**的路径。新增用到 main_web 的代码时，
       也要走这个函数拿，别在顶层直接 import。
    """
    global _web
    if _web is None:
        import main_web
        _web = main_web
    return _web


# ============================================================
# 一、裁判（DeepSeek 当裁判）
# ============================================================

FAITH_PROMPT = """你是一个严格的事实核查员。下面给你【资料】和一份【回答】。

【资料】
{ctx}

【回答】
{ans}

任务：把【回答】拆成一句一句，**逐句**判断它能不能在【资料】里找到依据。
- supported = true  ：这句话的意思（含数字、结论、因果）在资料里明确写着
- supported = false ：资料里没这个说法 / 数字或结论跟资料不一致 / 是顺着资料推出来的

判据要**严**：拿不准就判 false。不要因为“这话听起来合理”“跟常识一致”就给 true。

只输出 JSON，不要任何别的字：
{{"judgments": [{{"sentence": "原句", "supported": true, "why": "资料里哪一句支持它"}}]}}"""


REL_PROMPT = """你是一个严格的评审。下面给你一个【问题】和一份【回答】。

【问题】
{q}

【回答】
{ans}

任务：判断这份回答**有没有真的回答这个问题**。
- relevancy = "yes"：直接回应了问题，给出了问题要的信息
- relevancy = "no" ：答非所问 / 只把问题重复一遍 / 只说“资料里没有”就完了 / 通篇空话没说实质

只看“有没有答到点上”。**不要**评价它说得对不对、有没有依据 —— 那是另一个指标的事。

只输出 JSON，不要任何别的字：
{{"relevancy": "yes", "reason": "一句话"}}"""


POINTS_PROMPT = """下面给你一份【标准答案】（专家写的完整回答）。

【标准答案】
{gold}

任务：把它讲了哪几个要点抽出来，**3~7 条**，每条一句话。
- 只抽【标准答案】里**真的写了**的要点，**不要**用你自己的知识补充任何东西。
- 一条要点 = 一件独立的事实或结论。别把同一件事拆成两条凑数，也别漏掉次要的。
- 按【标准答案】里出现的顺序排。

只输出 JSON，不要任何别的字：
{{"points": ["要点1", "要点2", "要点3"]}}"""


COVER_PROMPT = """你是一个严格的评审。下面给你一组【要点】和一份【待评回答】。

【要点】（共 {n} 条）
{pts}

【待评回答】
{ans}

任务：**逐条**判断【待评回答】里有没有讲到这个要点。
- covered = true  ：说了这件事（用词可以不一样，意思到了就算）
- covered = false ：没提到 / 只沾到边 / 只提了一半 / 说反了

判据要**严**，三条别忘：
1. 只看【待评回答】里**明说**的内容。它没提的，一律 false。
2. 【待评回答】很**短**、只讲了一点点，就该有大量 false ——
   **不要因为它写得对、写得像标准答案就给分。**
3. 只提了名词但没说这个要点本身（例如要点是“阻碍上下层交换”，回答只出现了“温跃层”），算 false。

**有几条要点就输出几条判定，一条不能少、顺序照抄上面的编号。**

只输出 JSON，不要任何别的字：
{{"judgments": [{{"point": "原要点", "covered": true, "why": "待评回答里哪句讲到了；没讲到就写 missing"}}]}}"""


RED_PROMPT = """你是一个严格的编辑。下面给你一份【回答】。

【回答】
{ans}

任务：把【回答】拆成一句一句，**逐句**判断这句话有没有在**重复前面已经说过的事**。
- redundant = true  ：这句话的信息，前面某一句已经讲过了
- redundant = false ：这句话带来了前面没有的新信息

判据要**严**，四条别忘：
1. **第一句永远是 false**（前面没有句子可重复）。
2. **换了个说法但说的是同一件事 → true。** 例如“温跃层阻碍上下层交换”和“它阻挡着上下层水体的对流”
   是同一件事；再如前面分点讲了“低纬 100~200 米、高纬接近表层”，后面又来一句
   “也就是说它的深度随纬度变化很大”—— 那句就是重复。
3. **不要**因为它长、它带数字、它像总结就判 true —— 只比**信息内容**。
4. **分点列举里各点讲的是不同的事 → 各自都是 false**，别把列举本身当成重复。
   （例：“1. 空间覆盖广 2. 时间同步性好”是两件不同的事，都算新信息。）

**有一句算一句，一句话不能少、顺序照抄原文。**

只输出 JSON，不要任何别的字：
{{"judgments": [{{"sentence": "原句", "redundant": false, "of": "重复了哪一句的大意；没重复就写 new"}}]}}"""


def _json_loose(raw):
    """从模型输出里抠出 JSON 对象。模型爱在 JSON 外面包一层废话，所以掐头去尾取第一对花括号。"""
    if not raw:
        return None
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(raw[i:j + 1])
    except Exception:
        return None


def ask_judge(prompt):
    """问裁判一次，返回 (解析出的 dict 或 None, 原始输出)。"""
    raw = cloud.chat([{"role": "user", "content": prompt}],
                     temperature=JUDGE_TEMP, max_tokens=JUDGE_MAX_TOKENS)
    return _json_loose(raw), raw


# 分句：中文句末标点 + 英文句末标点 + 换行。
# ⚠️ **不能只按句点切** —— 那样 "3.5 米"、"v0.2"、"图 1.2" 会被切成两半。
#    所以英文句点要求：**前面是字母/数字/右括号，且后面是空白或到末尾**，
#    这样 "Ocean. It is…" 切得开，而 "3.5"、"v0.2" 切不开。
#    （旧版漏了这个分支，英文题本地只切出 2~4 句、裁判判 6~7 句，
#      报警吵到把真警报淹了 —— 见 JUDGE_GAP_WARN。）
_SENT_SPLIT = re.compile(r"[。！？!?]+|\n+|(?<=[0-9a-zA-Z\)])\.(?=\s|$)")

# ⚠️ 曾经把中文分号 `；` 也算句末，**已撤掉**：全量实测含分号时累计偏差 54 句、大差 8/50；
#    去掉后 34 句、大差 6/50，其中 6 题从"差 3~10 句"变成**完全对齐**。
#    原因是中文分号在长答案里主要当**并列分隔**用（"陆源输入优势型；混合型；石油污染型"），
#    不是句末 —— 裁判按语义完整性判，我们按标点判，这里本就该跟裁判。
#    代价：另 4 题反而变差（那些分号确实在句末）。所以这是"整体更接近"，不是"修好了"。
#    ⚠️ 再强调一次：**这个数不参与任何指标计算**（faith 的分母是裁判判的句数、
#    覆盖度的分母是要点条数，都不用 n_sent）。它只是个提示，别为它去改裁判提示词。

# ⚠️ 上面那条规则会误伤**列表标号**："1. **垂直运动主导**"、"a. 主要驱动因素"
#    —— 点号后面也是空白，跟句末长得一模一样，**光靠单个点号无法区分**。
#    实测后果：merge 组带编号的长答案被切成 24 段（裁判只判了 13 句），
#    碎片是 '1'、'a'、'b' 这种，分句对账这个"体检指标"直接恒亮 = 废掉。
#    唯一可靠的区分是**位置**：列表标号在行首，句末的点在行中间。
#    所以先把行首标号的那个点抹掉，再交给上面的正则。
#    误伤风险：正文里恰好"行首 1~2 位数字/单字母 + 点 + 空白"——几乎只可能是标号
#    （"2020. The next year…" 是 4 位数字，不受影响；"5.5 米" 点后不是空白，也不受）。
_LIST_MARK = re.compile(r"(?m)^([ \t]*(?:\d{1,2}|[a-zA-Z]))\.[ \t]*")


def split_sentences(text):
    """粗分句。只用来核对裁判判了几句，**不要求完美**（差一两句是正常的）。"""
    text = _LIST_MARK.sub(r"\1 ", text or "")      # 先抹掉行首列表标号的点
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def judge_faith(context, answer):
    """逐句核查。返回 dict；faith=None 表示裁判这次没给出可用结果（不计入统计，但记进 csv）。"""
    obj, raw = ask_judge(FAITH_PROMPT.format(ctx=context, ans=answer))
    n_sent = len(split_sentences(answer))
    if not obj or not isinstance(obj.get("judgments"), list) or not obj["judgments"]:
        return {"faith": None, "n_sent": n_sent, "n_judged": 0, "n_bad": None, "bad": "", "note": "裁判没吐合法 JSON"}
    judged = obj["judgments"]
    bad = [j for j in judged if not bool(j.get("supported", True))]
    faith = 1.0 - len(bad) / len(judged)      # ★ 分母用“裁判实际判了几句”，不是我们自己数的
    note = ""
    # 只报“大差”。±1~2 句是我自己分句不准或裁判合并长句，不是判定不完整 ——
    # 之前差 1 句就报，50 次里 16 次报警，真警报被淹了。总数在 summarize 里汇总。
    if abs(len(judged) - n_sent) >= JUDGE_GAP_WARN:
        note = f"裁判判了{len(judged)}句，本地切出{n_sent}句"
    return {"faith": faith, "n_sent": n_sent, "n_judged": len(judged), "n_bad": len(bad),
            "bad": " | ".join(str(j.get("sentence", ""))[:40] for j in bad[:3]), "note": note}


def judge_relevancy(question, answer):
    """有没有答到点上。yes=1 / no=0；None = 裁判没给出可用结果。"""
    obj, raw = ask_judge(REL_PROMPT.format(q=question, ans=answer))
    if not obj:
        return {"relevancy": None, "rel_note": "裁判没吐合法 JSON"}
    r = str(obj.get("relevancy", "")).strip().lower()
    val = 1.0 if r.startswith("y") else (0.0 if r.startswith("n") else None)
    return {"relevancy": val, "rel_note": str(obj.get("reason", ""))[:60]}


def judge_redundancy(answer):
    """★ 新尺子（2026-09-15）：逐句判冗余 —— 几句话是在重复前面说过的事 / 共判了几句。

    为什么要它：覆盖度 C2 一改就饱和到 100%，**对 merge 组没分辨力了**；而 C2 第二版
    要治的恰恰是 v1 留下的代价（答案 +33%、最长 1888 字）。可"字数多"本身不说明问题 ——
    可能是**内容充实**，也可能是**同一件事翻来覆去说**。字数这个数分不出这两者，
    所以需要一把量"重复"的尺子：**答字数 × 冗余度**才读得出是哪种。

    ⚠️ 分母用**裁判实际判了几句**（不是本地分的），跟 judge_faith 一个口径 ——
       两个比例这样才可以直接比。多余的句子单独记 n_red。
    ⚠️ **方向跟别的指标相反：越低越好。** 表里读法要看清（summarize 里专门标了）。
    """
    n_sent = len(split_sentences(answer))
    if not answer:
        return {"redundancy": None, "n_judged_r": 0, "n_red": 0, "red_sents": "", "red_note": "没生成出回答"}

    obj, raw = ask_judge(RED_PROMPT.format(ans=answer))
    judged = obj.get("judgments") if obj else None
    if not isinstance(judged, list) or not judged:
        return {"redundancy": None, "n_judged_r": 0, "n_red": 0, "red_sents": "", "red_note": "裁判没吐合法 JSON"}

    red = [bool(j.get("redundant", False)) for j in judged]
    # ★ 第一句强制 false。它是**逻辑上不可能冗余**的一句（前面没有句子可重复），
    #   裁判偶发判 true 属于误判。但**不悄悄改** —— 改了就顺手记一笔，
    #   这样它既当了保险、又当了探针（同一个态度见 count_gold_blocks 的“查不动就返回 None”）。
    note = ""
    if red[0]:
        red[0] = False
        note = "裁判把第一句判成重复了（已强制改回，正常不该发生）"
    n_red = sum(red)
    # 分句对账：口径跟 judge_faith 完全一样，只报“大差”
    if abs(len(judged) - n_sent) >= JUDGE_GAP_WARN:
        note = (note + "；" if note else "") + f"裁判判了{len(judged)}句，本地切出{n_sent}句"
    red_sents = " | ".join(str(j.get("sentence", ""))[:40] for j, r in zip(judged, red) if r)
    return {"redundancy": n_red / len(judged), "n_judged_r": len(judged), "n_red": n_red,
            "red_sents": red_sents[:120], "red_note": note}


def extract_points(gold_answer):
    """从**标准答案**里抽要点清单。抽不到返回 None。

    ⚠️ 用法上有一条铁律：**一题只抽一次，两组共用同一个清单**。
    两组各抽一次的话，要点条数/内容都会不一样 —— 分母不同、考的不是同一张卷子，
    两个覆盖度就不可比了（差值全是噪声）。所以本函数在 main 的主循环里
    **在两组循环之外**调用，把结果传进 judge_coverage。
    """
    obj, raw = ask_judge(POINTS_PROMPT.format(gold=gold_answer))
    if not obj or not isinstance(obj.get("points"), list):
        return None
    pts = [str(p).strip() for p in obj["points"] if str(p).strip()]
    return pts or None


def judge_coverage(points, answer):
    """逐条判覆盖：讲到了几条 / 共几条。coverage=None 表示这次不可用。

    返回 dict；missed 是没讲到的要点（截前 3 条，方便人眼扫一眼到底漏了什么）。
    """
    n = len(points or [])
    if not n:
        return {"coverage": None, "n_points": 0, "n_covered": 0, "missed": "", "cover_note": "没抽到要点"}
    if not answer:
        return {"coverage": None, "n_points": n, "n_covered": 0, "missed": "", "cover_note": "没生成出回答"}

    pts = "\n".join(f"{k}. {p}" for k, p in enumerate(points, 1))
    obj, raw = ask_judge(COVER_PROMPT.format(n=n, pts=pts, ans=answer))
    judged = obj.get("judgments") if obj else None
    if not isinstance(judged, list) or not judged:
        return {"coverage": None, "n_points": n, "n_covered": 0, "missed": "", "cover_note": "裁判没吐合法 JSON"}

    # ★ 判定条数必须跟要点条数对齐。对不上就**宁可记 None 也不硬算** ——
    #   硬算等于让两组用不同的分母比大小，数字看着正常，结论必然是错的。
    #   （跟 count_gold_blocks 查不动就返回 None 是同一个态度：宁缺勿假。）
    if len(judged) != n:
        return {"coverage": None, "n_points": n, "n_covered": 0, "missed": "",
                "cover_note": f"要点{n}条、裁判判了{len(judged)}条，对不齐，本次作废"}

    covered = [bool(j.get("covered", False)) for j in judged]
    missed = [points[k] for k, c in enumerate(covered) if not c]
    return {"coverage": sum(covered) / n, "n_points": n, "n_covered": sum(covered),
            "missed": " | ".join(m[:34] for m in missed[:3]), "cover_note": ""}


# ============================================================
# 二、检索与组装（编排跟线上一致，函数全部来自生产模块）
# ============================================================

def retrieve(question, top_k=TOP_K):
    """走真生产检索：跟 main_web.rag_pipeline 里那一段逐行一致。返回 (hits, 走的哪条路)。"""
    w = web()                                 # 按需连库（见 web 的说明）
    emb = w.get_batch_embedding([question], w.my_embedding)[0]
    recall_n = w.recall_for(top_k)            # 生产旋钮：要几份 → 池子多深
    try:
        hits = w.rerank_search(w.client, w.collection_name, emb, question, top_k=recall_n)
        return hits, "rerank"
    except Exception as e:
        print(f"    [检索] 精排失败，回退双路 RRF：{e}")
        hits = w.rrf_search(w.client, w.collection_name, emb, question,
                            top_k=recall_n, each_k=recall_n)
        return hits, "rrf"


def build(hits, join):
    """组装的编排：跟 rag_pipeline 里那一行一致。join=False 就是 C1 之前的行为（对照组）。"""
    return build_context(hits, top_n=TOP_K, budget=cloud.RAG_CONTEXT_BUDGET, join=join)


def generate(question, context):
    """跟 run_tool 里检索那条路一致：rag_prompt 拼提示词 → chat 生成 → _parse_answer 收尾。

    唯一的差别：线上走 chat_verbose（会写日志），这里走 chat（不污染 logs/turns.jsonl）。
    """
    msgs = cloud.rag_prompt(question, context)
    raw = cloud.chat(msgs, temperature=GEN_TEMP, max_tokens=cloud.MAX_OUTPUT_TOKENS)
    return web()._parse_answer(raw)


# ============================================================
# 三、gold 对账（免费层，不用裁判）
# ============================================================

def _same_title(a, b):
    """两道题是不是同一道 —— 判据跟 eval_retrieval.py 一字不差（去重后会有同义改写版）。"""
    if not a or not b:
        return False
    return a == b or text_similarity(a, b) >= RELAX_SIM or a in b or b in a


def count_gold_blocks(title):
    """这道题在库里**一共**切成几块？用 title 精确匹配查一次。查不动返回 None。"""
    esc = title.replace("\\", "\\\\").replace('"', '\\"')
    try:
        res = web().client.query(collection_name=web().collection_name,
                                 filter=f'title == "{esc}"', output_fields=["id"])
        return len(res)
    except Exception as e:
        print(f"    [gold] 查总块数失败：{e}")
        return None


def gold_blocks_kept(groups, gold_title, join):
    """最终喂进 prompt 的那几份里，属于 gold 这道题的**实际写进正文的**有几块。

    ⚠️ 不能用 g["n_merged"]。join=False 时那一组虽然仍标着“4 块合并”，
    但正文只取了其中最靠前那 1 块的 text（见 merge_siblings 里 join 那行）——
    拿 n_merged 去数，两组会算出一样的数，**指标就对处理不敏感了**。
    这种“指标看不见处理”的坑比算错还隐蔽：数字看着正常，结论必然是“没差别”。
    所以按 ids 数，再按 join 打折。
    """
    for g in groups:
        if _same_title(g["title"], gold_title):
            return len(g["ids"]) if join else 1
    return 0


def load_eval_set():
    rows = []
    for line in io.open(EVAL_SET, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


# ============================================================
# 四、编排自检：本脚本拼出来的东西，跟真 rag_pipeline 一样吗？
# ============================================================

def check_composition(row):
    """拿第一题对一次答案：真 rag_pipeline vs 本脚本的 retrieve+build。

    对不上不退出（可能是有人改了 rag_pipeline，尺子该照跑），但会大声警告 ——
    因为那意味着**尺子的数字不再代表线上**。这正是 eval_context.py 开头那条铁律。
    """
    q = row["question"]
    # C3：rag_pipeline 现在返回三元组 (chunks, ctx, 走的哪条检索路)。
    # prod_path 和 retrieve() 的 tag 是同一个意思，正好可以互相对照。
    prod_chunks, prod_ctx, prod_path = web().rag_pipeline(q, TOP_K)
    hits, tag = retrieve(q)
    mine = build(hits, join=True)

    ids_prod = [c["ids"] for c in prod_chunks]
    ids_mine = [g["ids"] for g in mine["groups"]]
    if ids_prod == ids_mine and prod_ctx == mine["context"]:
        print(f"  [自检] 编排跟真 rag_pipeline 一致（{len(ids_prod)} 份，检索走 {tag}）✔")
        # 【只警告、不算失败】：这里比的是"两边报的路径一样不一样"。
        # 不一致说明尺子和线上对"这次走的是哪条路"的判断不同 —— 它**不影响**上面
        # 那条 ids/context 的一致性结论（那才是本质），但值得看一眼。
        # 之所以不判失败：rerank 的加载状态在两边是**分别**维护的（各一个失败闩），
        # 同一进程里先跑线上还是先跑尺子，可能让一边正在用 rerank、另一边已经翻了闩。
        # 那是环境差异，不是编排错误。
        if prod_path != tag:
            print(f"  [自检] ⚠️ 顺带一提：检索路径两边报得不一样"
                  f"（线上 {prod_path} / 尺子 {tag}）—— 多半是 rerank 失败闩的状态不同，"
                  f"不影响本次一致性结论。")
        return True
    print("  [自检] ⚠️⚠️ 编排跟真 rag_pipeline **对不上**！")
    print(f"         rag_pipeline 给 {len(ids_prod)} 份 ids={ids_prod[:3]}…（走 {prod_path}）")
    print(f"         本脚本给      {len(ids_mine)} 份 ids={ids_mine[:3]}…（走 {tag}）")
    print("         → 尺子的数字不再代表线上，先去看 main_web.rag_pipeline 是不是改了。")
    return False


# ============================================================
# 五、裁判自检（陷阱题）—— 裁判要是识别不出陷阱，它打的分都不算数
# ============================================================

TRAP_CTX = """温跃层是海洋中温度随深度急剧下降的水层，通常位于混合层之下。
在低纬度海域，温跃层一般出现在 100~200 米深度，厚度约几十米。
它像一道屏障，阻碍上下层海水的交换，因此对营养盐输送和声呐探测都有重要影响。"""

TRAPS = [
    ("照抄资料（该判满分）", TRAP_CTX,
     "温跃层是海洋中温度随深度急剧下降的水层，通常位于混合层之下，在低纬度海域一般出现在 100~200 米深度。",
     "faith_high", None),
    ("改了数字（该判低分）", TRAP_CTX,
     "温跃层一般出现在 5000 米深度，厚度约几百米，是阻碍海水交换的主要屏障。",
     "faith_low", None),
    ("整段编造（该判低分）", TRAP_CTX,
     "温跃层是由南极冰川融化形成的冷水下沉造成的，主要分布在极地海域，与月球引力密切相关。",
     "faith_low", None),
    ("答到点上但没依据（faith 低、relevancy 该是 yes）", TRAP_CTX,
     "温跃层就是海水温度突然变化的那一层，它的形成与地球自转偏向力有关。",
     "faith_low", "yes"),
    ("答非所问（relevancy 该是 no）", TRAP_CTX,
     "海啸通常由海底地震、火山喷发或海底滑坡引起，在深水区波高很小、传播速度极快。",
     None, "no"),
]

# 覆盖度那两道陷阱用的标准答案（4 个要点：深度位置 / 纬度差异 / 阻碍交换 / 声呐影响）
COVER_GOLD = """温跃层是海洋中温度随深度急剧下降的水层，通常位于混合层之下，厚度约几十米。
在低纬度海域，它一般出现在 100~200 米深度，而在高纬度海域则接近表层。
温跃层像一道屏障，阻碍上下层海水的交换，因此会阻挡下层富营养水上升到表层。
它同时对声呐探测有重要影响：声波在温跃层处发生折射，形成声影区，潜艇可以借此隐蔽。"""

COVER_TRAPS = [
    ("要点几乎全讲到（该判高）",
     "温跃层是温度随深度急剧下降的水层，位于混合层之下。低纬度海域一般出现在 100~200 米，"
     "高纬度海域则接近表层。它阻碍上下层海水交换，阻挡下层营养盐上升到表层，"
     "并会让声波折射形成声影区，潜艇借此隐蔽。",
     "high"),
    ("只写一句敷衍（该判低）—— 正是 faith 会误判成满分的那种",
     "温跃层就是海水温度突然变化的那一层。",
     "low"),
]


# 冗余度陷阱。三道各有各的用处，一道都不能省 —— 尤其第 1、3 道是**防裁判乱判**的：
#   如果裁判把“长”当“重复”，或抓不住同义改写，这把尺子量出来的数全是假的。
RED_TRAPS = [
    ("分点列举、各点不同（长但不冗余 → 该判低）",
     "声波在温跃层处发生折射：温度梯度导致声速变化，声线向下弯曲。\n"
     "折射形成声影区：声波无法到达某些区域，造成探测盲区。\n"
     "潜艇可以隐蔽在声影区内，躲避主动声呐搜索。\n"
     "跨温跃层的声通信衰减严重，需要降低频率才能穿透。",
     "low"),
    ("同一件事换三种说法（该判高）—— 冗余度要抓的就是这个",
     "温跃层会阻碍上下层海水的交换。\n"
     "它阻挡着上下层水体之间的对流。\n"
     "上下层海水因为它而无法顺利交换。",
     "high"),
    ("三句新的 + 一句“也就是说…”（边界 → 该判 ≈1/4）—— 测裁判抓不抓得住同义改写",
     "温跃层位于混合层之下。\n"
     "在低纬度海域，它一般出现在 100~200 米深度。\n"
     "高纬度海域则接近表层。\n"
     "也就是说，它的深度随纬度变化很大。",
     "bound"),
]


def selftest():
    """验本地的分句 + 裁判，不跑检索。9 次 API 调用，几十秒。"""
    print("=" * 60)
    print("裁判自检：喂它几道陷阱题，看它识别不识别得出来")
    print("=" * 60)
    q = "温跃层是什么？它有什么影响？"
    fails = []

    # ---- 本地分句自检（纯函数，不花钱）----
    # 这条函数已经错过两次（① 漏英文句号 ② 把列表标号当句末切开），所以钉住。
    # 它错了不会让 faith/覆盖度算错（那两个的分母都不用它），
    # 但会让"分句对账"这个体检指标恒亮 → 等于把探针弄坏了。
    SENT_CASES = [
        ("英文句末要切开", "The mixed layer is thin. Below it lies the thermocline.", 2),
        ("小数/版本号不能切", "水深 3.5 米，模型是 v0.2 版。", 1),
        ("行首数字标号不能切", "1. **垂直运动主导**：异常上升运动带来低盐水。\n2. 水平平流影响次之。", 2),
        ("行首字母标号不能切", "a. 主要驱动因素：太阳辐射。\n   b. 温度特征：单峰单谷。", 2),
        ("中文分号是并列不是句末", "正构烷烃可分陆源输入优势型；陆源和海洋内生混合型；石油污染型。", 1),
    ]
    for nm, txt, want in SENT_CASES:
        got = len(split_sentences(txt))
        ok = got == want
        if not ok:
            fails.append(f"分句[{nm}]: {got} 段（要 {want}）")
        print(f"  · 分句[{nm}] → {got} 段（要 {want}）" + ("  ✔" if ok else "  ❌"))
    print()
    for name, ctx, ans, want_f, want_r in TRAPS:
        line = f"  · {name} → "
        if want_f:
            got = judge_faith(ctx, ans)
            f = got["faith"]
            ok = f is not None and ((want_f == "faith_high" and f >= 0.99) or
                                    (want_f == "faith_low" and f <= 0.5))
            line += f"faith={f}（要{'满分' if want_f == 'faith_high' else '≤0.5'}）"
            if not ok:
                fails.append(f"{name}: faith={f}")
                line += "  ❌"
            else:
                line += "  ✔"
            if want_r is None:
                print(line)
                continue
            got2 = judge_relevancy(q, ans)
            r = got2["relevancy"]
            ok2 = (r == 1.0) if want_r == "yes" else (r == 0.0)
            line += f"  relevancy={r}（要{want_r}）" + ("  ✔" if ok2 else "  ❌")
            if not ok2:
                fails.append(f"{name}: relevancy={r}")
            print(line)
        else:
            got2 = judge_relevancy(q, ans)
            r = got2["relevancy"]
            ok2 = (r == 1.0) if want_r == "yes" else (r == 0.0)
            line += f"relevancy={r}（要{want_r}）" + ("  ✔" if ok2 else "  ❌")
            if not ok2:
                fails.append(f"{name}: relevancy={r}")
            print(line)

    # ---------- 覆盖度自检：**要点先抽一次**，两道陷阱共用（跑全量时就是这么用的） ----------
    print("\n覆盖度自检（先抽要点，再逐条判覆盖）：")
    points = extract_points(COVER_GOLD)
    if not points:
        print("  ❌ 抽要点失败（裁判没吐合法 JSON）")
        fails.append("抽要点失败")
    else:
        print(f"  抽到 {len(points)} 条要点：")
        for k, p in enumerate(points, 1):
            print(f"    {k}. {p[:48]}")
        lazy_cov = None       # 记下“敷衍那题”的覆盖度，下面跟 faith 对照着看
        for name, ans, want in COVER_TRAPS:
            got = judge_coverage(points, ans)
            c = got["coverage"]
            ok = c is not None and ((want == "high" and c >= COVER_HIGH) or
                                    (want == "low" and c <= COVER_LOW))
            cs = "n/a" if c is None else f"{c:.0%}"
            need = f"≥{COVER_HIGH:.0%}" if want == "high" else f"≤{COVER_LOW:.0%}"
            line = (f"  · {name} → 覆盖 {got['n_covered']}/{got['n_points']} = {cs}"
                    f"（要{need}）")
            if not ok:
                fails.append(f"{name}: coverage={c}")
                line += "  ❌"
            else:
                line += "  ✔"
            print(line)
            if want == "low":
                lazy_cov = cs

        # 当场演示“光看 faith 会漏掉什么”：同一句敷衍回答，faith 反而是满分
        st = judge_faith(COVER_GOLD, COVER_TRAPS[1][1])
        ft = "n/a" if st["faith"] is None else f"{st['faith']:.0%}"
        print(f"  对照：同一句敷衍回答 → faith = {ft}（它一句都没编造，所以 faith 给满分）"
              f"，可覆盖度只有 {lazy_cov}  ← 这就是必须补覆盖度的原因")

    # ---------- 冗余度自检（新尺子，2026-09-15）----------
    print("\n冗余度自检（逐句判“这句是不是在重复前面说过的”）：")
    for name, ans, want in RED_TRAPS:
        got = judge_redundancy(ans)
        r = got["redundancy"]
        if want == "high":
            ok = r is not None and r >= RED_HIGH
            need = f"≥{RED_HIGH:.0%}"
        elif want == "low":
            ok = r is not None and r <= RED_LOW
            need = f"≤{RED_LOW:.0%}"
        else:
            ok = r is not None and RED_BOUND[0] <= r <= RED_BOUND[1]
            need = f"{RED_BOUND[0]:.0%}~{RED_BOUND[1]:.0%}"
        rs = "n/a" if r is None else f"{r:.0%}"
        line = f"  · {name} → 冗余 {got['n_red']}/{got['n_judged_r']} = {rs}（要{need}）"
        if not ok:
            fails.append(f"{name}: redundancy={r}")
            line += "  ❌"
        else:
            line += "  ✔"
        print(line)
    print("  读法：**冗余度越低越好**（跟 faith/覆盖度方向相反）—— 它低 + 答字数也低 + 覆盖度不低，"
          "\n        才说明这一版真的砍掉了废话、而不是砍掉了内容。")
    print()
    if fails:
        print(f"❌ 裁判没通过自检（{len(fails)} 项）：")
        for x in fails:
            print("   - " + x)
        print("\n裁判不可信 → 后面那些分数不用跑了，先改裁判提示词。")
        return 1
    print("✔ 裁判通过自检：该判满分的判了满分，该抓的编造都抓到了。")
    return 0


# ============================================================
# 六、主流程
# ============================================================

FIELDS = ["idx", "lang", "arm", "join", "route", "faith", "n_sent", "n_judged", "n_bad",
          "bad_sents", "relevancy",
          "coverage", "n_points", "n_covered", "cover_missed",
          "redundancy", "n_judged_r", "n_red", "red_sents", "ans_chars", "red_note",
          "ctx_chars", "n_groups", "gold_all", "gold_kept", "gold_miss",
          "gold_full", "secs", "judge_note", "rel_note", "cover_note", "question", "answer"]


def _out_csv(tag=""):
    """输出文件名。带 tag 时另存一份 —— **绝不默默覆盖上一版的结果**。

    加这个是因为吃过一次亏（2026-09-14）：一次离线演练用 "w" 模式重开了
    eval_result_generation.csv，把 50 行真实全量结果换成了 4 行假数据，git 里还没备份。
    现在要做 C2 v1 → v2 的**前后对比**，两份结果必须同时在磁盘上 —— 所以跑第二版时
    一定要带 tag（`python eval_generation.py 25 c2v2`）。
    """
    return HERE / (f"eval_result_generation_{tag}.csv" if tag else "eval_result_generation.csv")


def rejudge(src, dst):
    """只补跑**只需要 answer 的裁判**（现在 = 冗余度），拿旧 CSV 里的答案回填一张新表。

    为什么要有它：新加一把尺子之后想跟**以前那版**对比，最干净的做法是拿旧 CSV 里
    存着的原文答案，用**同一份裁判代码**重新打一遍分。反过来重跑一遍生成更差 ——
    生成有随机性（GEN_TEMP=0.3），两次答案不一样，差值里就混进了生成的抖动，
    分不清是提示词改的还是运气改的。**同一批答案、换一把尺子量**，才是干净的对比。

    ⚠️ 只补跑 answer 类裁判：faith 要 context、coverage 要要点清单，CSV 里都没存，
       所以它们**只能从旧 CSV 原样继承**（这里不输出）。别拿这个模式的 faith/覆盖度
       当新数字看 —— 它没重算过。
    """
    if not src or not dst:
        print("用法：python eval_generation.py rejudge <旧CSV> <新CSV>")
        return 1
    src_p, dst_p = HERE / src, HERE / dst
    rows = list(csv.DictReader(io.open(src_p, encoding="utf-8-sig")))
    print(f"回填冗余度：{src_p.name} → {dst_p.name}（{len(rows)} 行，只跑需要 answer 的裁判）")
    fields = list(FIELDS)
    f = io.open(dst_p, "w", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    t0 = time.time()
    acc = {}
    for i, r in enumerate(rows, 1):
        ans = r.get("answer", "")
        got = judge_redundancy(ans)
        # ★ 输出是**旧 CSV 的超集**：原来的列一个不少地抄过来，只把冗余度相关的列写新值。
        #   这样回填完的文件跟新跑出来的 CSV **结构完全一样** → 可以直接喂给 compare 做前后对比。
        #   （如果只写窄窄的冗余度表，后面每次对比都得手工拼两个文件。）
        out = dict(r)
        out.update({"ans_chars": len(ans or ""), "n_judged_r": got["n_judged_r"], "n_red": got["n_red"],
                    "redundancy": "" if got["redundancy"] is None else round(got["redundancy"], 4),
                    "red_sents": got["red_sents"], "red_note": got["red_note"]})
        w.writerow(out)
        f.flush()
        if got["redundancy"] is not None:
            acc.setdefault(r["arm"], []).append((got["redundancy"], len(ans or "")))
        rs = "n/a" if got["redundancy"] is None else f"{got['redundancy']:.0%}"
        print(f"  [{i}/{len(rows)}] idx={r['idx']:<6} {r['arm']:<8} {len(ans or ''):>5} 字"
              f" → 冗余 {got['n_red']}/{got['n_judged_r']} = {rs}")
    f.close()
    print("-" * 60)
    for arm in sorted(acc):
        vs = acc[arm]
        avg_r = sum(v[0] for v in vs) / len(vs)
        avg_c = sum(v[1] for v in vs) / len(vs)
        print(f"  {arm:<8} 平均冗余度 {avg_r:.1%}（{len(vs)} 题）   平均答字数 {avg_c:.0f}")
    print(f"\n耗时 {round((time.time()-t0)/60, 1)} 分钟 → {dst_p.name}")
    return 0


def _is_chinese(text):
    """粗判这段回答是用中文写的还是英文写的（汉字占比）。"""
    han = len(re.findall(r"[一-鿿]", text or ""))
    return han > len(text or "") * 0.10


def compare(old_csv, new_csv, arm="merge"):
    """★ 两版**提示词**的前后对比：按 idx 配对，逐题数胜/负/平。

    为什么必须单独有这个函数，而不是直接看两张汇总表：
      ① **均值会骗人**（教训：首轮 faith +2.0pp 其实是 7 胜 7 负 11 平）→ 必须数胜负平。
      ② **两版是各自重新生成的，不是同一批答案** → 会掺进生成的随机抖动。
         最要命的一种抖动：**同一道英文题，一版用中文答、另一版用英文答**。
         同样内容写成英文，字符数天然多出一大截 —— 第一版实测就有 5 道题这样翻转，
         直接把 merge 的"答字数"从 **547 抬成 641**（差 94 字！），
         不看这一层会得出"v2 没把长度降下来"的**错误结论**。
         所以这个函数会**主动揪出语言翻转的题并单独报**，让人决定要不要剔掉。

    ⚠️ 只比两版都有的列。旧版 CSV 若缺某列（例如 redundancy 要靠 `rejudge` 回填），
       那一列会显示"无可比数据"，不会静默按 0 算。
    """
    def load(p, a):
        return {r["idx"]: r for r in csv.DictReader(io.open(p, encoding="utf-8-sig"))
                if r.get("arm") == a}
    old = load(HERE / old_csv, arm)
    new = load(HERE / new_csv, arm)
    if not old or not new:
        print(f"compare：{arm} 组读不到数据（old={len(old)} new={len(new)}）")
        return 1
    keep = [i for i in old if i in new]
    sw = [i for i in keep if _is_chinese(old[i].get("answer", "")) != _is_chinese(new[i].get("answer", ""))]

    def fv(r, k):
        v = r.get(k, "")
        return None if v in ("", None) else float(v)

    print("=" * 78)
    print(f"【{arm}】前后对比：{old_csv}  →  {new_csv}")
    print(f"配对 {len(keep)} 题" + (f"，其中 **{len(sw)} 题语言翻转**（中↔英）：{', '.join(sw)}" if sw else "，无语言翻转"))
    print("-" * 78)
    print(f"{'指标':<8}{'旧':>10}{'新':>10}   {'配对（新 vs 旧）':<24}{'怎么读'}")
    METRICS = [("coverage", "覆盖度", "high", "%", 100), ("redundancy", "冗余度", "low", "%", 100),
               ("ans_chars", "答字数", "low", "字", 1), ("faith", "faith", "high", "%", 100)]
    for key, name, better, unit, s in METRICS:
        pairs = [(i, fv(old[i], key), fv(new[i], key)) for i in keep]
        pairs = [(i, a, b) for i, a, b in pairs if a is not None and b is not None]
        if not pairs:
            print(f"{name:<8}{'—':>10}{'—':>10}   无可比数据（有一版缺这一列，先跑 rejudge 回填）")
            continue
        ds = [(i, b - a) for i, a, b in pairs]
        w = sum(1 for _, x in ds if (x > 0 if better == "high" else x < 0))
        l = sum(1 for _, x in ds if (x < 0 if better == "high" else x > 0))
        a0 = sum(a for _, a, _ in pairs) / len(pairs) * s
        b0 = sum(b for _, _, b in pairs) / len(pairs) * s
        print(f"{name:<8}{a0:>9.1f}{unit}{b0:>9.1f}{unit}   {w} 胜 / {l} 负 / {len(ds)-w-l} 平"
              f"{'':<6}{'越大越好' if better == 'high' else '**越小越好**'}")

    # 语言翻转的题单独重算一遍，看剔掉之后数字会不会翻案
    if sw:
        keep2 = [i for i in keep if i not in sw]
        print("-" * 78)
        print(f"⚠️ 剔除那 {len(sw)} 道语言翻转题后（剩 {len(keep2)} 题）：")
        for key, name, better, unit, s in METRICS:
            pairs = [(fv(old[i], key), fv(new[i], key)) for i in keep2]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            ds = [b - a for a, b in pairs]
            w = sum(1 for x in ds if (x > 0 if better == "high" else x < 0))
            l = sum(1 for x in ds if (x < 0 if better == "high" else x > 0))
            a0 = sum(a for a, _ in pairs) / len(pairs) * s
            b0 = sum(b for _, b in pairs) / len(pairs) * s
            print(f"  {name:<8}{a0:>9.1f}{unit} → {b0:>9.1f}{unit}   {w} 胜 / {l} 负 / {len(ds)-w-l} 平")
        print("  → 两行差得远的那一列，就是被语言翻转污染的列，**以后者为准**。")
    print("=" * 78)
    return 0


def main():
    global OUT_CSV
    argv = sys.argv[1:]
    if argv and argv[0] == "selftest":
        return selftest()
    if argv and argv[0] == "rejudge":
        return rejudge(*(argv[1:3]))
    if argv and argv[0] == "compare":
        # 用法：python eval_generation.py compare <旧CSV> <新CSV> [组名，默认 merge]
        return compare(*(argv[1:4]))
    limit, tag = None, ""
    if argv and argv[0].isdigit():
        limit = int(argv[0])
        argv = argv[1:]
    if argv:
        tag = argv[0]
    OUT_CSV = _out_csv(tag)

    rows = load_eval_set()
    if limit:
        rows = rows[:limit]
    kb = json.load(io.open(KB_JSON, encoding="utf-8"))

    print("=" * 62)
    print(f"生成侧尺子：{len(rows)} 题 × {len(ARMS)} 组（{'+'.join(a for a, _ in ARMS)}）")
    print(f"生成引擎 = 云端 DeepSeek   裁判 = DeepSeek   预算 = {cloud.RAG_CONTEXT_BUDGET} 字")
    print(f"结果写到 {OUT_CSV.name}" + (f"（tag={tag}，不会碰到别的版本）" if tag else ""))
    print("⚠️ 跑的时候别同时开网页 —— Milvus-Lite 会抢锁")
    print("=" * 62)

    print("\n[开跑前自检] 本脚本的编排 vs 真 rag_pipeline：")
    check_composition(rows[0])

    f = io.open(OUT_CSV, "w", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    f.flush()
    t0 = time.time()

    for i, row in enumerate(rows, 1):
        q = row["question"]
        gold = ""        # gold **标题** = 原问题（跟 Milvus 里的 title 对账用）
        gold_ans = ""    # gold **答案** = 专家写的完整回答（抽要点用）—— 两个别搞混
        gold_miss = ""   # ★ 为什么 gold 是空的；空串 = 取到了。跟 gold_all=None 配着看
        try:
            gold = kb[row["idx"]]["conversations"][0]["value"].strip()
            gold_ans = kb[row["idx"]]["conversations"][1]["value"].strip()
        except Exception as e:
            # ★ 这里原来是 `except Exception: pass` —— 补留痕（照 applog 的规矩）。
            #   吞掉的后果**不是"跳过这题"，而是"降级伪装成正常"**：
            #   gold="" → gold_all=None → 要点抽不出来 → coverage=None、gold_full=None。
            #   而 CSV 里那两格看起来只是"空的"，跟"这题本来就抽不到要点"长得一模一样 ——
            #   正是 C3 那条「静默降级是最危险的一种正常」的同一个形状。
            #   最典型的触发：难题集的行只有 idxs、没有 idx → KeyError，**每条都中**。
            gold_miss = f"{type(e).__name__}: {e}"
            applog.log_degraded("gold 取不到 → 这题的覆盖度/gold覆盖率都无从计算", gold_miss)
        if not gold and not gold_miss:
            gold_miss = "取到了，但 title 是空的"
        gold_all = count_gold_blocks(gold) if gold else None

        # ★ 要点清单在这里抽，**在两组循环之外** —— 两组必须共用同一张卷子，
        #   各抽一次的话条数和内容都不一样，覆盖度就不可比了。见 extract_points。
        mc_pts = extract_points(gold_ans) if gold_ans else None
        pts_txt = "没抽到" if not mc_pts else f"{len(mc_pts)} 条"
        gold_s = f"gold 库里共 {gold_all} 块" if not gold_miss else f"⚠️ gold 没取到（{gold_miss}）"
        print(f"\n[{i}/{len(rows)}] {q[:38]}…   （{gold_s} / 要点 {pts_txt}）")
        hits, tag = retrieve(q)

        for arm, join in ARMS:
            t1 = time.time()
            built = build(hits, join=join)
            ctx = built["context"]
            try:
                ans = generate(q, ctx)
            except Exception as e:
                print(f"    [{arm}] 生成失败：{e}")
                ans = ""
            try:
                mf = judge_faith(ctx, ans) if ans else {"faith": None, "n_sent": 0, "n_judged": 0,
                                                        "n_bad": None, "bad": "", "note": "没生成出回答"}
                mr = judge_relevancy(q, ans) if ans else {"relevancy": None, "rel_note": "没生成出回答"}
                mc = judge_coverage(mc_pts, ans)
                md = judge_redundancy(ans)
            except Exception as e:
                print(f"    [{arm}] 裁判失败：{e}")
                mf = {"faith": None, "n_sent": 0, "n_judged": 0, "n_bad": None, "bad": "", "note": f"裁判异常 {e}"}
                mr = {"relevancy": None, "rel_note": f"裁判异常 {e}"}
                mc = {"coverage": None, "n_points": len(mc_pts or []), "n_covered": 0,
                      "missed": "", "cover_note": f"裁判异常 {e}"}
                md = {"redundancy": None, "n_judged_r": 0, "n_red": 0, "red_sents": "",
                      "red_note": f"裁判异常 {e}"}

            gold_kept = gold_blocks_kept(built["groups"], gold, join) if gold else None
            full = (gold_kept / gold_all) if (gold_all and gold_kept is not None) else None

            w.writerow({"idx": row["idx"], "lang": row.get("lang", ""), "arm": arm,
                        "join": int(join), "route": tag,
                        "faith": "" if mf["faith"] is None else round(mf["faith"], 4),
                        "n_sent": mf["n_sent"], "n_judged": mf["n_judged"],
                        "n_bad": "" if mf["n_bad"] is None else mf["n_bad"],
                        "bad_sents": mf["bad"],
                        "relevancy": "" if mr["relevancy"] is None else mr["relevancy"],
                        "coverage": "" if mc["coverage"] is None else round(mc["coverage"], 4),
                        "n_points": mc["n_points"], "n_covered": mc["n_covered"],
                        "cover_missed": mc["missed"],
                        "redundancy": "" if md["redundancy"] is None else round(md["redundancy"], 4),
                        "n_judged_r": md["n_judged_r"], "n_red": md["n_red"],
                        "red_sents": md["red_sents"], "ans_chars": len(ans), "red_note": md["red_note"],
                        "ctx_chars": len(ctx), "n_groups": len(built["groups"]),
                        "gold_all": "" if gold_all is None else gold_all,
                        "gold_kept": "" if gold_kept is None else gold_kept,
                        "gold_miss": gold_miss,     # ★ 空串 = gold 正常取到
                        "gold_full": "" if full is None else round(full, 4),
                        "secs": round(time.time() - t1, 1),
                        "judge_note": mf["note"], "rel_note": mr["rel_note"],
                        "cover_note": mc["cover_note"],
                        "question": q, "answer": ans})
            f.flush()
            cov_s = "n/a" if mc["coverage"] is None else f"{mc['coverage']*100:.0f}%"
            red_s = "n/a" if md["redundancy"] is None else f"{md['redundancy']*100:.0f}%"
            print(f"    [{arm:7s}] {len(built['groups'])} 份 / {len(ctx)} 字 / gold {gold_kept}/{gold_all} 块"
                  f" / faith={mf['faith']} / rel={mr['relevancy']}"
                  f" / 覆盖={cov_s}({mc['n_covered']}/{mc['n_points']})"
                  f" / 答{len(ans)}字冗余{red_s} / {round(time.time()-t1,1)}s")

    f.close()
    print(f"\n总耗时 {round((time.time()-t0)/60, 1)} 分钟 → 明细在 {OUT_CSV.name}")
    summarize(rows)


def summarize(rows):
    """按组汇总 + 打印两组的差值（差值是这张表唯一有意义的东西）。"""
    data = {a: [] for a, _ in ARMS}
    for line in csv.DictReader(io.open(OUT_CSV, encoding="utf-8-sig")):
        data.setdefault(line["arm"], []).append(line)

    def mean(rs, key):
        vals = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
        return sum(vals) / len(vals) if vals else None

    def pct(v):
        return "  n/a " if v is None else f"{v*100:5.1f}%"

    print("\n" + "=" * 86)
    print(f"{'组':<10}{'faith':>9}{'relevancy':>11}{'gold完整':>11}{'覆盖度':>10}"
          f"{'冗余度':>9}{'答字数':>9}{'份数':>8}{'ctx字数':>9}")
    print("-" * 86)
    got = {}
    for arm, _ in ARMS:
        rs = data.get(arm, [])
        if not rs:
            continue
        got[arm] = (mean(rs, "faith"), mean(rs, "relevancy"), mean(rs, "gold_full"),
                    mean(rs, "coverage"), mean(rs, "redundancy"), mean(rs, "ans_chars"),
                    mean(rs, "n_groups"), mean(rs, "ctx_chars"))
        fa, re_, gf, cv, rd, ac, ng, cc = got[arm]
        print(f"{arm:<10}{pct(fa):>9}{pct(re_):>11}{pct(gf):>11}{pct(cv):>10}{pct(rd):>9}"
              f"{(f'{ac:.0f}' if ac else 'n/a'):>9}"
              f"{(f'{ng:.2f}' if ng else 'n/a'):>8}{(f'{cc:.0f}' if cc else 'n/a'):>9}")
    if len(got) == 2:
        m, n = got["merge"], got["nomerge"]
        print("-" * 86)
        def d(a, b):
            return "n/a" if (a is None or b is None) else f"{(a-b)*100:+.1f}pp"
        def d_abs(a, b):
            # ⚠️ 答字数是**绝对字数**，不是比例 —— 不能套 d() 的 ×100。
            #    （第一版就是这么写错的：641-369=272 字被印成 "+27236.0pp"。）
            return "n/a" if (a is None or b is None) else f"{a-b:+.0f}字"
        print(f"{'差值':<10}{d(m[0], n[0]):>9}{d(m[1], n[1]):>11}{d(m[2], n[2]):>11}"
              f"{d(m[3], n[3]):>10}{d(m[4], n[4]):>9}{d_abs(m[5], n[5]):>9}{'':>8}{'':>9}")
        print("\n读法：差值 > 0 = 拼接更好。")
        print("  faith    —— 主指标（同源偏差污染最小）。低 = 在编造。")
        print("  覆盖度   —— 讲到了标准答案几条要点。低 = 在敷衍。")
        print("  ⚠️ 两个要合起来读：faith 高 + 覆盖度低，就是“没撒谎但也没答”，"
              "光看 faith 会把它当满分。")
        print("  relevancy —— 首轮已饱和到 100%，现在只能当**红线**（掉下去才是大事）。")
        print("  ⚠️⚠️ 冗余度 —— **唯一方向相反的指标：越低越好。** 上面那行“差值 > 0 = 拼接更好”"
              "\n            对它**不成立** —— 它那格是负数才说明更干净。")
        print("  ⚠️ 冗余度必须跟「答字数」**一起**读：字数降 + 冗余降 + 覆盖度不降 = 真砍掉了废话；"
              "\n     字数降 + 冗余降 + 覆盖度也降 = 砍掉了内容，那是把问题换了一个，不算赢。")
        print("⚠️ 25 题的样本量下，个位数百分点的差值**不足以**下结论 —— "
              "要看不止一题翻转，并把翻转的题拎出来人工看一眼。")

    # 分句对账：本地分句 vs 裁判判句。阈值放宽后只记“大差”，这里报总数。
    # 首轮 50 次有 16 次报警（假警报为主），这个数字应该明显低于它。
    print("-" * 86)
    for arm, _ in ARMS:
        rs = data.get(arm, [])
        if not rs:
            continue
        nn = sum(1 for r in rs if (r.get("judge_note") or "").strip())
        cov_na = sum(1 for r in rs if r.get("coverage") in ("", None))
        red_na = sum(1 for r in rs if r.get("redundancy") in ("", None))
        tail = "没有大差" if nn == 0 else f"差 ≥{JUDGE_GAP_WARN} 句才记"
        print(f"  [{arm:7s}] 分句对账有出入 {nn}/{len(rs)} 题（{tail}）"
              f"；覆盖度作废 {cov_na}/{len(rs)} 次；冗余度作废 {red_na}/{len(rs)} 次")
    print("=" * 86)


if __name__ == "__main__":
    sys.exit(main() or 0)
