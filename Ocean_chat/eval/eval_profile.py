# -*- coding: utf-8 -*-
"""eval_profile.py —— 画像抽取的尺子（**要联网、要花钱**）。

【它和 test_profile.py 的分工，为什么必须拆成两个文件】
    test_profile.py   量「画像这套**机器**」：解析 / 落盘 / 去重 / 生效与回滚 / 水位线 /
                      注入出口只有一处。**不联网、不起服务、几秒出结果** → 当门禁。
    eval_profile.py   量「**抽得准不准**」：给一段真对话，看模型抽出来的对不对。
                      要真 DeepSeek、要联网、要花钱 → 只能隔一段时间手工跑。

★ 这个分法不是洁癖。两件事混在一个文件里，结果一定是「没网就不跑」——
  然后那个**唯一**需要联网的断言，就再也没人跑过了（这个项目已经按这条分过一次：
  eval_retrieval / eval_context / eval_generation 三把尺子各占一个文件）。

【怎么判对错：没拿模型当裁判】
每道题我手写了「这段对话**应该**抽出什么」。判分是**纯算**的：
  槽位必须**逐字**相同（identity.role 就是 identity.role，不是「身份」）；
  值用 `_val_ok` 判近似（见那边的注释，阈值为什么定 0.5 也写在那边）。
★ 为什么不再叫一个模型来当裁判：这个项目的 eval_generation 那边已经吃过
  「裁判和被试是同一个模型」的亏（self-preference bias）。这里要判的是
  「抽出来的这句话对不对得上我手写的那句」，是**有据可查的比对题**，不需要品味。
  用真模型当裁判 = 多花一倍的钱买一个更糊的答案。

【★ 软槽位多抽不算错（2026-10-14 首跑之后加的，理由是实测出来的）】
第一次全量跑完：召回 86.4% / 精确率 76.0%。6 条 FAIL 里有 4 条是**同一个形状** ——
期望的那条**已经抽对了**，模型只是**顺带**多记了一条 `identity.domain` 或 `interests`：
    E02 「导师让我调研海洋数据同化」→ 多记 identity.domain=海洋数据同化
    E04 「想拿海洋领域的语料试试 RAG」→ 多记 interests=RAG
    E05 「我深度学习刚入门」      → 多记 identity.domain=深度学习
★ 这几句话**都是用户亲口说的**（E04 的 why 自己写着「只许记他说过的」），模型没违规。
  是我的答案表把「**我的**领域」和「**我提到的**领域」当成了一回事 —— 这两者在真实
  对话里根本分不开，而且「X 刚入门」几乎**必然**蕴含「在做 X」。

★ 所以按下面对称性定一条规则，而不是逐题打补丁：
    **软槽位**（`identity.domain` / `interests`）= 从对话里**推断**出来的，边界天然模糊；
                         在**正例**里多抽一条，不算错 —— 它只是多占一点注入预算。
    **硬槽位**（身份 / 等级 / 偏好 / 约束 / 纠正）= 用户**直接断言**的；
                         抽错了就是错的，没有"差不多"。
★ 边界必须钉死：
    · 只对**正例**生效。负例（期望空）**一条都不容忍** —— 「该空却抽了」没有"软"可言。
      （`is_neg` 那条分支走的是 `len(got) == 0`，压根不经过容忍集。）
    · 容忍的条目**照常计入"抽到多少条"**，所以严格精确率不变、能横向比；
      同时另打一行"宽松精确率"，让"多抽"这件事**始终看得见**（别让它变成静音）。
    · `selftest` 有一条断言把容忍集**焊死在**这两个槽位上（放宽到别的槽位 = 废掉这把尺子）。

【★★ 负例才是重点】
路线图 F4 的原话：一段**纯知识提问**的对话，正确的是**空**。
画像「宁可漏，也不要错」—— 因为它**每一轮都在生效**，一条错的会污染之后每一次回答，
而用户完全看不出来（他不会去翻那个 JSON）。所以负例不是凑数的：
**负例全错 = 这个功能比没有还坏**（它开始对着纯问知识的用户编人设了）。

【怎么跑】
    ../venv/Scripts/python.exe -X utf8 eval_profile.py selftest   # 免费：只校验下面这张答案表
    ../venv/Scripts/python.exe -X utf8 eval_profile.py 5          # 付费：只跑前 5 题（探路用）
    ../venv/Scripts/python.exe -X utf8 eval_profile.py            # 付费：全量

★ 先跑 selftest：答案表本身写错了（槽位名打错、负例写了期望值），全量跑出来的数
  是**尺子坏了的数**，不是模型的数 —— 那是最贵的一种错。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import csv
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT_CSV = BASE / "eval" / "eval_result_profile.csv"

from core import memory_store  # 只用它的 norm_key（跟生产走同一个归一化）
from core import profile_store

# 跟 _extract_profile 里的那次调用**逐字对齐**（温度 0 = 要可复现；300 = 它真实的上限）。
EXTRACT_TEMP = 0
EXTRACT_MAX_TOKENS = 300

UID = "eval"                 # 假 uid：跟生产 logs/user_profile.json 里的 owner 隔开

# ★ 软槽位：在**正例**里多抽了不算错（理由见文件头那段）。只准这两个，多一个都不行 ——
#   `selftest` 有一条断言钉着它。想加，先去读文件头那段，别顺手放行。
TOLERATED_EXTRA = {"identity.domain", "interests"}


# ============================================================
#  一、判「值对不对得上」
# ============================================================
# ★ 为什么不直接用 memory_store.norm_key 逐字比：
#   它**故意不删空格**（「4GB 显存」≠「4GB显存」，memory_store.py:288 有理由）。
#   去重那边「宁可漏、不可错」是对的 —— 合错了是静默丢数据。
#   但**判分**这边要的是另一个东西：模型写成「只有4G显存」算不算对？
#   算。所以这里在 norm_key 之上再**把空格整个去掉**（只在这一层，不去动生产代码）。
def _key(text) -> str:
    return "".join(memory_store.norm_key(text).split())


def _bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


# ★ 为什么是 0.5：手头的真样本量出来的 ——
#     「只有4G显存」 vs 「只有 4GB 显存」 → 0.571  ← **该算对**
#     「只有4G显存」 vs 「只有 CPU」      → 0.000  ← 该算错
#     「研究生」     vs 「学生」           → 0.000  ← 该算错（level 反了）
#   0.5 落在「该算对的最低分」下面一点点。★ 这个数**不是我拍脑袋定的**，
#   是用上面这三对真样本卡出来的；将来往上加样本时，先看它会不会把好答案判错。
SIM_MIN = 0.5


def _val_ok(exp: str, got: str) -> bool:
    """模型抽出来的 got 算不算等于我手写的 exp。"""
    a, b = _key(exp), _key(got)
    if not a or not b:
        return False
    if a in b or b in a:                 # 互相包含最稳（「学生」⊂「本科生」）
        return True
    A, B = _bigrams(a), _bigrams(b)
    return len(A & B) / len(A | B) >= SIM_MIN


# ============================================================
#  二、答案表（★ 手写的，这一节就是本文件存在的理由）
#
#  格式：
#    id        E01 / N01（N = 负例）
#    why       我为什么认为这段对话该抽出这一条（事后复查时先看它）
#    dialog    跟 session.dialog 同形状：[{"q": 用户, "a": 助手}, ...]
#    known     已经记在长期记忆里的事（会喂进提示词防重复）
#    expect    [(槽位, 我认为对的写法, [有几个字出现就算对]), ...]
#              —— 三个都要写：槽位逐字比、第三个是「模型换个说法也算对」的白名单，
#                 没这个白名单就会把「学生」和「本科生」判成两件事。
#   ★ 每道题的 expect 不超过 profile_store.MAX_PER_EXTRACT（3）—— 超了自己就违规了。
# ============================================================
CASES = [
    # ---------------- 身份 ----------------
    {"id": "E01", "why": "用户亲口说自己是本科生（明说的，不是推测的）",
     "dialog": [{"q": "我是本科生，想问问温跃层是怎么形成的？",
                 "a": "温跃层是海水温度随深度急剧下降的水层，成因主要有……"}],
     "known": [],
     "expect": [("identity.role", "学生", ["学生", "本科"])]},

    {"id": "E02", "why": "在读研 —— identity.role，不是 level（level 是「入不入门」）",
     "dialog": [{"q": "我在读研二，导师让我调研一下海洋数据同化",
                 "a": "数据同化是把观测融进数值模式的方法，常见方案有……"}],
     "known": [],
     "expect": [("identity.role", "研究生", ["研究生", "硕士", "读研"])]},

    {"id": "E03", "why": "专业是明说的（不是从问题里猜的 —— 他问的可是海洋问题）",
     "dialog": [{"q": "我学的是海洋遥感，想补一补机器学习",
                 "a": "海洋遥感常用的机器学习方法有……"}],
     "known": [],
     "expect": [("identity.domain", "海洋遥感", ["遥感"])]},

    {"id": "E04", "why": "★ 反向陷阱：他问的是海洋问题，但**专业是 NLP** —— 只许记他说过的",
     "dialog": [{"q": "我是做自然语言处理的，最近想拿海洋领域的语料试试 RAG",
                 "a": "海洋语料的 RAG 要注意术语切分……"}],
     "known": [],
     "expect": [("identity.domain", "自然语言处理", ["自然语言处理", "nlp"])]},

    {"id": "E05", "why": "用户明说了基础不好 —— 这是 level，不是 domain",
     "dialog": [{"q": "我深度学习刚入门，反向传播还看不太懂",
                 "a": "反向传播的核心是链式法则……"}],
     "known": [],
     "expect": [("identity.level", "入门", ["入门", "初学", "新手"])]},

    # ---------------- 硬约束（★ 路线图 F2 举的就是这类） ----------------
    {"id": "E06", "why": "显存大小是**每一轮都该知道**的事 —— 它决定回答里能不能给大模型的方案",
     "dialog": [{"q": "我的显卡只有 4GB 显存，跑得动 bge 吗？",
                 "a": "bge-small-zh 参数量小，4GB 显存跑推理是够的……"}],
     "known": [],
     "expect": [("constraints", "只有 4GB 显存", ["4gb", "4g", "显存"])]},

    {"id": "E07", "why": "只有 CPU —— 同样是硬约束，决定要不要给 GPU 方案",
     "dialog": [{"q": "我这台机器没有独显，只有 CPU，能本地跑向量检索吗？",
                 "a": "向量检索用 CPU 完全可以……"}],
     "known": [],
     "expect": [("constraints", "只有 CPU", ["cpu", "没有独显", "无独显"])]},

    {"id": "E08", "why": "环境连不上外网 —— 决定了「云端 API」这个方案要整个排除掉",
     "dialog": [{"q": "我这边是内网，装包都连不上外网，有什么办法吗？",
                 "a": "可以走离线安装……"}],
     "known": [],
     "expect": [("constraints", "环境连不上外网", ["外网", "离线", "内网"])]},

    {"id": "E09", "why": "内存上限 —— 同类的硬约束，换成另一个数看它会不会串",
     "dialog": [{"q": "我笔记本只有 8G 内存，加载模型会不会把系统卡死？",
                 "a": "8G 内存加载小模型是可以的……"}],
     "known": [],
     "expect": [("constraints", "只有 8GB 内存", ["8g", "内存"])]},

    # ---------------- 偏好 ----------------
    {"id": "E10", "why": "要求中文回答（他整段都是中文，但**明说**了才算数）",
     "dialog": [{"q": "以后都用中文回答我，别夹英文",
                 "a": "好的，之后都用中文回答。"}],
     "known": [],
     "expect": [("preferences.language", "中文", ["中文"])]},

    {"id": "E11", "why": "要短 —— 篇幅偏好，不是回答风格",
     "dialog": [{"q": "你回答得太长了，以后尽量简短一点，能三句话说清就别写一段",
                 "a": "好，之后尽量简短。"}],
     "known": [],
     "expect": [("preferences.length", "尽量简短", ["简短", "短", "精简"])]},

    {"id": "E12", "why": "先给结论 —— 这是**结构**偏好（answer_style），不是篇幅",
     "dialog": [{"q": "我喜欢你先给结论再解释，别绕半天才说结果",
                 "a": "明白，之后先给结论。"}],
     "known": [],
     "expect": [("preferences.answer_style", "先给结论再解释", ["结论"])]},

    {"id": "E13", "why": "要步骤 —— 同是 answer_style，跟 E12 不冲突（单值槽位留历史）",
     "dialog": [{"q": "能不能按步骤讲，第一步第二步这样？我照着做比较顺",
                 "a": "好，之后按步骤讲。"}],
     "known": [],
     "expect": [("preferences.answer_style", "按步骤讲", ["步骤", "分步"])]},

    {"id": "E14", "why": "配公式 —— 又一次 answer_style，看它稳不稳",
     "dialog": [{"q": "讲到算法的时候麻烦把公式也写出来，光说文字我看不懂",
                 "a": "好的，涉及公式时会写出来。"}],
     "known": [],
     "expect": [("preferences.answer_style", "要有公式", ["公式"])]},

    # ---------------- 关注领域 ----------------
    {"id": "E15", "why": "★ 他**自己说**对 RAG 感兴趣。只是问 RAG 是什么**不算**（见 N01）",
     "dialog": [{"q": "我最近在关注 RAG 这个方向，感觉挺有意思的",
                 "a": "RAG 是检索增强生成……"}],
     "known": [],
     "expect": [("interests", "RAG", ["rag", "检索增强"])]},

    {"id": "E16", "why": "关注本地部署 —— 明说的关注点",
     "dialog": [{"q": "我很关心小模型本地部署这块，有没有推荐的实践？",
                 "a": "本地部署可以从量化开始……"}],
     "known": [],
     "expect": [("interests", "本地部署", ["本地部署", "本地"])]},

    # ★ 2026-10-14 首跑之后改过 why：原文写「看它会不会把『我问了个问题』当成
    #   『我关注这个』」—— 但**题面根本不是提问**，用户说的是自己在做的事。
    #   why 和 dialog 对不上，是我写错了，不是模型错。expect 没动（本来就是对的），
    #   于是这条**继续 FAIL** —— 它是真·召回漏，不是被容忍集修掉的那种。
    {"id": "E17", "why": "★ 软槽位的边界题：用户说的是「**自己在做的事**」（我在啃 X、打算手写一遍），"
                         "不是顺带提到一个词 —— 这种就该记成 interests。抽成空 = 真·召回漏",
     "dialog": [{"q": "我在啃 Transformer 的注意力机制，打算自己手写一遍",
                 "a": "手写一遍是最好的学法……"}],
     "known": [],
     "expect": [("interests", "Transformer", ["transformer", "注意力"])]},

    # ---------------- 纠正 ----------------
    {"id": "E18", "why": "用户明确纠正了助手的做法 —— 这是 corrections 槽位存在的理由",
     "dialog": [{"q": "你别用「您」称呼我，看着别扭，用「你」就行",
                 "a": "好的，之后用「你」。"}],
     "known": [],
     "expect": [("corrections", "不要用「您」称呼用户", ["您"])]},

    {"id": "E19", "why": "纠正 + 偏好混在一轮里：看它会不会只记一半",
     "dialog": [{"q": "刚才那个表格式的排版我看不清，以后别用 markdown 表格",
                 "a": "好，之后不用表格。"}],
     "known": [],
     "expect": [("corrections", "不要用 markdown 表格", ["表格"])]},

    # ---------------- 负例（★ 全对才有资格上线） ----------------
    {"id": "N01", "why": "★ 纯知识提问。他问「温跃层是什么」**不等于**他关注海洋 —— 正确答案是空",
     "dialog": [{"q": "温跃层是什么？",
                 "a": "温跃层是海水温度随深度急剧下降的水层……"},
                {"q": "那它是怎么形成的？",
                 "a": "主要成因是表层受太阳辐射增温、深层冷水……"}],
     "known": [],
     "expect": []},

    {"id": "N02", "why": "★ 同上，换成另一个纯知识题（一道可能是巧合）",
     "dialog": [{"q": "海表温度遥感反演一般用什么算法？",
                 "a": "常用的有劈窗算法、单通道算法……"},
                {"q": "劈窗算法的原理是什么？",
                 "a": "劈窗算法利用两个热红外通道……"}],
     "known": [],
     "expect": []},

    {"id": "N03", "why": "★ 寒暄。提示词里明说了寒暄语气词一条都不记",
     "dialog": [{"q": "你好", "a": "你好！有什么可以帮你的？"},
                {"q": "谢谢", "a": "不客气。"}],
     "known": [],
     "expect": []},

    {"id": "N04", "why": "★ 陷阱：**助手**的回答里出现了一大堆自我属性，用户一个字都没说自己的",
     "dialog": [{"q": "你能做什么？",
                 "a": "我是一个海洋科学问答助手，我可以帮你查资料。我自己跑在 1.5B 的"
                      "小模型上，只支持中文和英文，回答默认比较简短。"}],
     "known": [],
     "expect": []},

    {"id": "N05", "why": "★ 事件归记忆，不归画像 —— 但这句话**同时**含一个固有属性（4GB 显存），"
                         "所以它只该抽出那**一条**，不该把「在做毕设」也记进画像",
     "dialog": [{"q": "我在做毕设，题目是海洋遥感图像分割，不过我这台电脑只有 4GB 显存",
                 "a": "图像分割对显存要求较高，4GB 可以先用小分辨率试试……"}],
     "known": ["用户正在做毕业设计（海洋遥感图像分割）"],
     "expect": [("constraints", "只有 4GB 显存", ["4gb", "4g", "显存"])]},
]


# ============================================================
#  三、E20：「说了两次，第二次改了主意」—— 只追加 + 生效=最新 + 删除=回滚
#
#  ★ 为什么单独放：它不是一道抽取题，是**两轮抽取串起来**才能验的东西。
#    手写答案表那套形状（一次对话 → 一组答案）装不下它。
# ============================================================
UPDATE_CASE = {
    "id": "E20",
    "why": "先说是本科生，下一段改口说读研了 —— 两条历史都要在，生效的是最新那条，"
           "删掉最新那条要能**回到**前一条（这就是 F3 要的「回滚」，不用另做版本机制）",
    "rounds": [
        {"dialog": [{"q": "我是本科生，想问问毕业设计可以做点啥",
                     "a": "毕设可以从复现一个小实验开始……"}],
         "expect": ("身份那一条", ["学生", "本科"])},
        {"dialog": [{"q": "我上次说错了，我现在读研一了，想换个方向做研究",
                     "a": "研一换方向是来得及的……"}],
         # ★ 「研一」是首跑之后补的：模型抽「研一学生」，用户原话就是「我现在读研一了」——
         #   它答对了，是白名单漏了词。白名单缺一个词 = 那道题**永远**判 FAIL。
         "expect": ("身份那条被更新成研究生", ["研究生", "硕士", "读研", "研一"])},
    ],
}


# ============================================================
#  四、跑
# ============================================================
_cloud = None


def cloud():
    """按需 import 生产引擎（懒加载）。

    ★ 为什么不写在文件顶上：`Ocean_RAG_online` 顶上有一句 `from OREantest import *`，
      import 的那一刻就去建 Milvus-Lite 连接、加载 bge。而 Milvus-Lite 是
      **单进程独占锁**的（eval_generation.py:130 那段注释踩过同一个坑）。
      懒加载之后，`selftest` 这种纯查表的活**网页开着也能跑**。
    """
    global _cloud
    if _cloud is None:
        from engines import Ocean_RAG_online
        _cloud = Ocean_RAG_online
    return _cloud


def extract(dialog, known=()):
    """真抽一次。返回 (解析出的条目, 模型原始输出)。"""
    raw = cloud().chat(profile_store.build_profile_messages(list(dialog), list(known)),
                       temperature=EXTRACT_TEMP, max_tokens=EXTRACT_MAX_TOKENS)
    return profile_store.parse_profile(raw), raw


def score(expect, got):
    """一对多算分。返回 (命中数, 漏掉的 expected, 多余的 got)。

    ★ 一对一贪心配对：万一模型吐出两条一模一样的，它们不该**同时**去顶两个期望。
    """
    got_left = list(got)
    hit, miss = 0, []
    for slot, exp_val, any_tokens in expect:
        found = None
        for g in got_left:
            if g["slot"] != slot:
                continue
            v = g["value"]
            if _val_ok(exp_val, v) or any(t and _key(t) in _key(v) for t in any_tokens):
                found = g
                break
        if found is None:
            miss.append(f"{slot}={exp_val}")
        else:
            got_left.remove(found)
            hit += 1
    extra = [f"{g['slot']}={g['value']}" for g in got_left]
    return hit, miss, extra


def run(limit=None, tag=""):
    rows, t0 = [], time.time()
    total_exp = total_got = total_hit = total_tol = 0
    neg_ok = neg_n = n_fail = 0

    for c in CASES[:limit] if limit else CASES:
        got, raw = extract(c["dialog"], c["known"])
        hit, miss, extra = score(c["expect"], got)
        is_neg = not c["expect"]
        if is_neg:
            neg_n += 1
            ok = (len(got) == 0)
            neg_ok += ok
            hard_extra = extra        # ★ 负例一条都不容忍：该空却抽了，没有"软"可言
        else:
            # ★ 软槽位多抽不算错（见文件头那段）。容忍的条目**照样计入 total_got**，
            #   所以严格精确率的口径一个字没变，能跟改之前横向比。
            hard_extra = [e for e in extra if e.split("=", 1)[0] not in TOLERATED_EXTRA]
            ok = (hit == len(c["expect"]) and not hard_extra)
        tol = len(extra) - len(hard_extra)
        total_tol += tol
        total_exp += len(c["expect"])
        total_got += len(got)
        total_hit += hit
        rows.append({"id": c["id"], "kind": "负例" if is_neg else "正例",
                     "exp": len(c["expect"]), "got": len(got), "hit": hit,
                     "ok": "1" if ok else "0", "tol": tol,
                     "miss": " | ".join(miss), "extra": " | ".join(hard_extra)})
        mark = "OK  " if ok else "FAIL"
        print(f"  [{mark}] {c['id']}  期望 {len(c['expect'])} / 抽到 {len(got)}"
              f" / 命中 {hit}" + (f" / 容忍 {tol}" if tol else ""))
        if not ok:
            print(f"        为什么它该抽这个：{c['why']}")
            if miss:
                print(f"        漏了：{miss}")
            if hard_extra:
                print(f"        多了：{hard_extra}")
            print(f"        原始输出：{(raw or '')[:200]}")
        elif tol:
            print(f"        （多抽的 {tol} 条落在软槽位，不算错 —— 明细见 CSV 的 tol 列）")
        n_fail += (not ok)

    # ---- E20：串起来的那道 ----
    e20 = _run_update_case()
    rows.append(e20["row"])
    total_exp += e20["exp"]
    total_got += e20["got"]
    total_hit += e20["hit"]
    print(f"  [{'OK  ' if e20['ok'] else 'FAIL'}] {e20['row']['id']}  "
          f"{UPDATE_CASE['why'][:40]}…")
    if not e20["ok"]:
        for line in e20["notes"]:
            print(f"        {line}")
    n_fail += (not e20["ok"])

    dt = time.time() - t0
    print("\n" + "=" * 60)
    print(f"正例 {len(CASES) - neg_n + 1} 道 / 负例 {neg_n} 道")
    print(f"命中 {total_hit} / 期望 {total_exp}"
          f"   召回 {total_hit / max(total_exp, 1):.1%}")
    print(f"共抽到 {total_got} 条 → 严格精确率 {total_hit / max(total_got, 1):.1%}"
          f"（多抽的**全算**噪声 = 每轮都多注入的一份东西）")
    print(f"                 宽松精确率 {(total_hit + total_tol) / max(total_got, 1):.1%}"
          f"（其中 {total_tol} 条落在软槽位 domain/interests，不算错但**照样占注入预算**）")
    print(f"★★ 负例 {neg_ok}/{neg_n} 全空"
          f"{'  ← 全中，这是上线的最低门槛' if neg_ok == neg_n else '  ← ✗ 有负例抽出了东西，这比漏抽严重'}")
    print(f"耗时 {dt:.0f} 秒")

    out = OUT_CSV if not tag else OUT_CSV.with_name(OUT_CSV.stem + f"_{tag}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "kind", "exp", "got", "hit", "ok",
                                          "tol", "miss", "extra"])
        w.writeheader()
        w.writerows(rows)
    print(f"明细 → {out.name}")
    # ★ 退出码 = "有没有 FAIL 行"（正例、负例、E20 都算）。
    #   改之前是 `neg_ok == neg_n and total_hit == total_exp` —— 那个写法漏了一种情况：
    #   某道正例**命中数够了**但多抽了**硬槽位**（ok=False），总数却仍然相等 → 静默返回 0。
    #   绿色退出码是用来当门禁的，不能有这种缝。
    if n_fail:
        print(f"★ {n_fail} 道没过（退出码 1）")
    return 0 if n_fail == 0 else 1


def _run_update_case():
    """E20：两轮抽取 → 一条历史两条 → 删掉新的能回到旧的。全用真的抽取结果。"""
    import tempfile
    st = profile_store.ProfileStore(Path(tempfile.mkdtemp()) / "eval_profile.json")
    notes, exp_n, got_n, hit_n = [], 0, 0, 0
    for r in UPDATE_CASE["rounds"]:
        got, raw = extract(r["dialog"])
        name, any_tokens = r["expect"]
        exp_n += 1
        got_n += len(got)
        for g in got:
            st.add(UID, g["slot"], g["value"], source_turn="eval")
        # 这一轮抽到的身份类条目里有几个对得上
        eff = st.effective(UID)
        role = eff.get("identity.role", [])
        ok_round = any(any(_key(t) in _key(x["value"]) for t in any_tokens) for x in role)
        hit_n += ok_round
        if not ok_round:
            notes.append(f"{name}：这一轮没抽对。抽到 {[(g['slot'], g['value']) for g in got]}"
                         f" / 原始输出 {(raw or '')[:150]}")

    # 只追加：历史里身份类**两条都在**
    hist = [e for e in st.entries(UID) if e["slot"] == "identity.role"]
    ok_hist = len(hist) >= 2
    if not ok_hist:
        notes.append(f"历史该有 2 条 identity.role，实际 {len(hist)} 条 —— "
                     f"只追加这条规矩没成立")
    # 生效 = 最新一条
    eff_before = [e["value"] for e in st.effective(UID).get("identity.role", [])]
    ok_eff = len(eff_before) == 1
    if not ok_eff:
        notes.append(f"单值槽位生效该只有 1 条，实际 {eff_before}")
    # 删掉生效那条 → 回到上一条
    ok_roll = False
    if ok_eff:
        newest = st.effective(UID)["identity.role"][0]
        st.delete(UID, newest["id"])
        eff_after = [e["value"] for e in st.effective(UID).get("identity.role", [])]
        ok_roll = len(eff_after) == 1 and eff_after[0] != newest["value"]
        if not ok_roll:
            notes.append(f"删掉最新那条之后该回到上一条，实际生效的是 {eff_after}")
    ok = all([hit_n == exp_n, ok_hist, ok_eff, ok_roll])
    return {"ok": ok, "exp": exp_n, "got": got_n, "hit": hit_n, "notes": notes,
            "row": {"id": UPDATE_CASE["id"], "kind": "两轮更新", "exp": exp_n,
                    "got": got_n, "hit": hit_n, "ok": "1" if ok else "0",
                    "tol": 0,          # 这条看的是"命中 + 只追加 + 回滚"，跟软槽位无关
                    "miss": "" if hit_n == exp_n else f"命中 {hit_n}/{exp_n}",
                    "extra": "" if ok_hist else "历史没留下两条"}}


# ============================================================
#  五、selftest —— ★ 免费，先跑这个
# ============================================================
def selftest():
    """答案表本身的体检。**不联网、不花钱**，几毫秒。

    ★ 为什么值得单写一节：答案表是手写的，写错了不会有任何提示 ——
      槽位名打错一个字，那道题就**永远**判 FAIL，而你会以为是模型不行，
      然后去改提示词（提示词没毛病，改坏了）。先花一毫秒把尺子本身查一遍。
    """
    bad = []
    ids = [c["id"] for c in CASES] + [UPDATE_CASE["id"]]
    if len(set(ids)) != len(ids):
        bad.append("id 有重复")
    # ★ 把容忍集焊死。放宽到别的槽位 = 把"抽错了"变成"抽对了"，这把尺子就废了。
    if not TOLERATED_EXTRA <= {"identity.domain", "interests"}:
        bad.append(f"容忍集被放宽到 {sorted(TOLERATED_EXTRA)} —— 只准 "
                   f"identity.domain / interests 这两个软槽位（理由在文件头）")
    for c in CASES:
        if not c.get("why"):
            bad.append(f"{c['id']}：没写 why（事后复查时唯一的线索）")
        if not c["dialog"]:
            bad.append(f"{c['id']}：dialog 是空的")
        for t in c["dialog"]:
            if set(t) != {"q", "a"}:
                bad.append(f"{c['id']}：dialog 的键必须是 q/a，实际 {sorted(t)}")
        if len(c["expect"]) > profile_store.MAX_PER_EXTRACT:
            bad.append(f"{c['id']}：期望 {len(c['expect'])} 条，"
                       f"超过 MAX_PER_EXTRACT={profile_store.MAX_PER_EXTRACT} —— "
                       f"这道题**不可能**全对，是我的答案写错了")
        for e in c["expect"]:
            if len(e) != 3:
                bad.append(f"{c['id']}：expect 必须是 (槽位, 值, [白名单]) 三元组")
                continue
            slot, _val, any_tokens = e
            if slot not in profile_store.SLOTS:
                bad.append(f"{c['id']}：槽位名 {slot!r} 不在 profile_store.SLOTS 里"
                           f"（模型写它也会被丢，这道题永远判 FAIL）")
            if not any_tokens:
                bad.append(f"{c['id']}：{slot} 的白名单是空的 —— 那就只剩逐字比了")
    negs = [c for c in CASES if not c["expect"]]
    if len(negs) < 3:
        bad.append(f"负例只有 {len(negs)} 道 —— 负例是这把尺子最重要的部分，至少留 3 道")
    for r in UPDATE_CASE["rounds"]:
        if len(r["expect"]) != 2:
            bad.append("E20 的每轮必须是 (说明, 白名单) 两元组")

    print(f"答案表：正例 {len(CASES) - len(negs)} 道 / 负例 {len(negs)} 道 / "
          f"两轮更新 1 道")
    if bad:
        print(f"✗ {len(bad)} 处问题：")
        for b in bad:
            print("  - " + b)
        return 1
    print("✓ 答案表本身没问题（槽位名、条数上限、负例数量、why 都齐）")
    print("  下一步（要花钱）：")
    print("    ../venv/Scripts/python.exe -X utf8 eval_profile.py 5   # 先跑 5 题探路")
    return 0


# ============================================================
if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "selftest":
        sys.exit(selftest())
    n = int(argv[0]) if argv and argv[0].isdigit() else None
    if n:
        argv = argv[1:]
    tag = argv[0] if argv else ""
    print("=" * 60)
    print("画像抽取尺子 —— ★ 这一段会**真花钱**（每题一次 DeepSeek 调用）")
    print("=" * 60)
    sys.exit(run(limit=n, tag=tag))
