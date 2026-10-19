# -*- coding: utf-8 -*-
"""
profile_store.py —— Phase F 用户画像记忆。

【它解决什么问题】
E 阶段（memory_store.py）记的是「**发生过什么**」：一堆条目，**按需求**用余弦召回，
阈值 0.50 把关。F 记的是另一件事：「**用户是个什么人**」——

| | 长期记忆（E）| 用户画像（F）|
|---|---|---|
| 记什么 | 发生过什么（事件/事实）| 用户是个什么人（属性/偏好）|
| 形态 | 一堆条目，**按需检索**（不是每次都用）| 一张**固定结构的表**，**每轮都注入**|
| 增长 | 无限增长 | **有上限**（槽位固定，写满就更新）|
| 类比 | 日记 | 名片 |

⇒ 因为画像**每轮都进 system prompt**，它错了代价更大、**而且每轮都在付**。
   所以两条通道的取用方式**故意不同**：记忆有阈值、可能一条都不给；画像无条件、全给。
   「F 要更保守」指的是**抽取**要更严，不是把通道关掉。

【★ 与记忆重叠时谁让路：记忆让路】
同一条事实（尤其硬约束，比如「用户的电脑只有 4GB 显存」）两边都可能记 ——
`memory_store.KINDS` 里有个 `constraint`，F2 的槽位里也有个 `constraints`。
定的规矩是：**属性/偏好/硬约束住画像**（每轮都在，不看分数），
**事件/事实住长期记忆**（按需召回），而 `main_web.memory_context` 会把
「已经在画像里的那条」从召回结果里滤掉。
  ★ 为什么是记忆让路、不是画像让路：硬约束是「每一轮都该知道」的东西。
    让画像让路 = 它继续受 0.50 阈值管 —— 问偏一点就一句都不注入，
    而「我的显卡多大」这件事根本不该取决于这一轮问得像不像。
  本模块的 `keys()` 就是给那道"让路"用的（给出必须让路的那些键）。

【存哪：logs/user_profile.json】
  · 顶层**按 uid 分**（`{"owner": {...}}`）。路线图 F3 原话是「单人；将来多用户就按
    user_id 分文件」—— ★ **故意偏离**：这个项目刚因为 uid 没钉死做过一次迁移
    （`_migrate_uid.py`）。把 uid 放进顶层键是零成本，免掉第二次迁移，
    而且让「跨 uid 隔离」这条不变式的测法跟记忆那边**一模一样**。
  · **一个 JSON 对象，不是 jsonl 事件流**（跟 memory.jsonl **故意不一样**）。理由：
    这份文档每个 uid 只有一份、必须整体读写；硬套事件流只会多出一层 replay 折叠。
    ⚠️ 因此每次改动都是**整体重写**（临时文件 + os.replace，同 memory_store._rewrite）。
      路线图 F3 那条「**只追加、不覆盖**」说的是**语义**（历史留着、能回滚），
      **不是写盘方式** —— 别把这两件事读混。
  · `indent=2` 落盘：这个文件的读者是**人**（要能 `cat` 出来核，面板坏了还得靠它）。
  · **不落向量、不建 Milvus**（同 memory_store：几百条用不上向量索引，而 Milvus-Lite 是
    单进程独占锁，网页开着就跑不了尺子）。画像连编码器都不需要 —— 它不按相似度取。

【生效值 = 最新那条】
每个叶子存的是**一串历史** `[{"id","value","ts","source_turn"}, ...]`，最新的生效。
  · 单值槽位（identity.* / preferences.*）注入时只取最新 1 条；
  · 多值槽位（interests / constraints / corrections）注入时取最新 MAX_EFFECTIVE 条；
  · **删掉最新那条 = 自动回到上一条** —— 于是页面上那个「删除」按钮同时就是 F3 要的**回滚**。

★ 本模块是**纯模块**：不 import main_web、不连 Milvus、**不加载模型**、不读环境变量。
  理由跟 session.py / memory_store.py / context_builder.py 一模一样 ——
  Milvus-Lite 的单进程锁让"测试不能 import main_web"，所以画像这件事必须自己站得住，
  test_profile.py 才能直接 `import profile_store`，不起服务、不占锁。

  ⚠️ 但**模型调用不在这个文件里**：本模块只负责"该问什么"（build_profile_messages）
    和"问回来的东西怎么解析"（parse_profile），真正发请求的是 main_web.py。
    切割理由同 memory_store / context_builder：**这两个纯函数才是要被反复测的部分**，
    而它们不需要网络就能测。

尺子：test_profile.py（纯逻辑 + AST，不花钱）
    + eval_profile.py（20 组人工标准答案，**要真模型**，跟 test_* 分开）。
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

# ★ 这两个是**故意复用** memory_store 的实现，不是抄一份：
#   · norm_key —— "同一句话的不同写法"这条规矩只该有一个定义。各写一份 = 两个真相，
#     而两个真相分不出谁对（记忆那边已经为一模一样的理由把它抽成模块级函数了）。
#   · _loads_json_loose —— 从模型输出里抠 JSON 要容忍的那几种情况（围栏 / 前后有废话 /
#     裸数组）跟记忆抽取**一模一样**，两套解析器必然漂移。
#   memory_store 也是纯模块（不 import main_web / 不连 Milvus），所以这里不成环。
from core.memory_store import norm_key, _loads_json_loose   # noqa: F401

ROOT = Path(__file__).resolve().parent.parent          # ★ 项目根（本文件住在 core/ 里）
PROFILE_PATH = ROOT / "logs" / "user_profile.json"

# ---------------------------------------------------------------- 槽位
# ★ **定死枚举**，不让模型自由发挥（路线图 F2）。理由跟 memory_store.KINDS 一样：
#   自由格式会让"抽得对不对"无从判定，人工写标准答案的尺子也没法比。
#   模块内部统一用**点号路径**寻址 —— 9 个叶子，一个地址空间。
SLOTS = (
    "identity.role",            # 身份：学生 / 工程师
    "identity.domain",          # 领域：海洋遥感 / 自然语言处理
    "identity.level",           # 程度：入门 / 熟练
    "interests",                # 关注领域（多值）
    "preferences.answer_style", # 要什么风格的答案
    "preferences.language",     # 要什么语言
    "preferences.length",       # 要什么篇幅
    "constraints",              # 硬约束（多值）
    "corrections",              # 用户纠正过我的地方（多值）
)

# 多值槽位：注入时取最新几条（其余的作为历史留在文件里）。单值槽位只取最新 1 条。
LIST_SLOTS = ("interests", "constraints", "corrections")

# 给人看的标签。★ 放在这里而不是模板里：**槽位名和它的中文说法必须成对改**
#   （模板里散一份、这里一份，改了一处就是"面板上少了一行"这种不报错的病）。
# ⚠️ 它只负责"叫什么"，不负责"怎么排版" —— 排版是 main_web._page_context 的活
#   （跟 memory 那边 memory_store 出数据 / memory_context 出措辞同一个分法）。
SLOT_LABELS = {
    "identity.role": "身份",
    "identity.domain": "领域",
    "identity.level": "程度",
    "interests": "关注",
    "preferences.answer_style": "回答风格",
    "preferences.language": "语言",
    "preferences.length": "篇幅",
    "constraints": "硬约束",
    "corrections": "纠正过我的",
}

# ---------------------------------------------------------------- 上限
# 多值槽位**注入**时最多取几条（路线图 F2：interests 最多 8 条）。超出的留作历史。
MAX_EFFECTIVE = 8

# 每个叶子的**历史**封顶，超了丢最老的。F1 的「有上限」：这份文档不能无限长。
# 定 32 而不是 8：历史本来就是给"回滚"用的，留得比生效的多才有得回。
MAX_HISTORY = 32

# 注入文本的**总长**硬上限（字符）。★ 画像**每一轮**都在付 prompt 预算，
#   没有天花板 = 一个越用越贵的洞。超了在**行边界**上截断（绝不截半行）。
MAX_BLOCK_CHARS = 600

# 抽取一次最多记几条。**保守**是这一版的主基调（同 memory_store.MAX_PER_TURN）：
#   与其写进去一堆边角料让一周后的观察变糊，不如先卡住上限。
MAX_PER_EXTRACT = 3

# 喂给抽取模型时：最多几轮对话、每轮正文截多长。
# ★ 画像的输入是**一整段**（不是一轮），不受这个上限就是"越聊越贵"。
#   代价：只喂最近的对话，第 1 轮说过、之后再没提过的属性可能抽不到 ——
#   但"每次离开会话都抽一次"这个时机本来就在补它。
MAX_FEED_TURNS = 12
MAX_FEED_ANSWER = 400

# ★ 兜底触发线：这段会话从上次抽完又涨了这么多轮，就在**这一轮结束时**抽一次。
#   为什么必须有它：代码里**没有「会话结束」这个事件**（session.select 一个字节都不写盘，
#   24 小时自动过期在 2026-10-12 被故意删掉）。只靠"离开时抽"，用户一直不点「新对话」
#   就永远不更新 —— 画像功能会看起来像是坏的。
MIN_TURNS_TO_EXTRACT = 3


# ============================================================
#  抽取提示词 —— ★ 整个 F 里**唯一有难度**的地方
#
#  技术实现（落盘、解析、去重）都是体力活，真正决定这套东西能不能用的是这段话。
#  ⚠️ 改它之前先想清楚：它错了不会报错，只会**安安静静地记错**，
#    而画像错了会污染**以后每一轮**回答（比记忆更狠 —— 记忆还得先被召回才生效）。
# ============================================================
PROFILE_SYSTEM = """你从【一段对话】里挑出【用户是个什么人】的信息，填进固定的槽位。

★ 你要填的是"名片"，不是"日记"：
  名片 = 用户**本人固有的**属性（他是谁、偏好什么、有什么硬约束）——
         这些东西过一个月仍然成立；
  日记 = 这一段时间**发生过什么**（他在做哪个项目、聊过哪些话题）——
         那些归【长期记忆】，不归你。

slot 只能取下面这 9 个值（必须**逐字**一致）：
  identity.role              用户是什么身份      例子：「学生」「后端工程师」
  identity.domain            用户处在哪个领域    例子：「海洋遥感」「自然语言处理」
  identity.level             用户的熟练程度      例子：「入门」「熟练」
  interests                  用户关注的领域/话题 例子：「RAG」「本地部署模型」
  preferences.answer_style   用户要什么风格的答案 例子：「要简短」「要按步骤讲」
  preferences.language       用户要什么语言      例子：「中文」
  preferences.length         用户要什么篇幅      例子：「尽量短」
  constraints                用户的硬约束        例子：「只有 4GB 显存」「只有 CPU」
  corrections                用户纠正过你的地方  例子：「不要写 markdown 表格」

★★ 只记录**用户自己说过的**。下面这些**一条都不要记**：
  · 你从问题里**推测**出来的（用户没明说，就是你猜的）—— 这是最常见的错法
  · 知识库里能查到的知识（「温跃层是什么」这种）
  · **你自己回答里说过的话**
  · 寒暄、感谢、语气词
  · 【已经记在长期记忆里的】**事件和事实**（比如"用户在做某个项目"）——
    那些已经在那边了，再写一遍就是同一件事说两遍。
    ⚠️ 但**固有属性**（身份、偏好、硬约束）**该写就写**，即使长期记忆里有过类似的话：
       画像每一轮都会生效，这是它存在的理由。

⚠️ 大部分对话里正确的答案是**空数组**，这是正常且常见的（纯知识问答就该是空的）。
   不要为了"有产出"硬凑 —— 一条错的画像会污染**以后每一轮**回答，而用户看不出来。
   宁可漏，也不要错。

value 写成**一句话的一小截**（用「用户」指代，不要用他/她），不要带换行。

只输出 JSON，不要任何别的话：
{"profile": [{"slot": "identity.role", "value": "学生"}]}

最多 3 条。没有就给 {"profile": []}。"""


# ============================================================
#  纯函数（不起服务、不联网就能测的那两个）
# ============================================================
def _flat(text, limit=None):
    """把一段文本压成**一行的短语**：所有空白（含换行、全角空格）折成一个空格。

    ★ 为什么在**写入**这一层就压，而不是只在注入时压：
      换行是伪造 system 提示词段落的原料（画像是从用户输入里抽出来的 = 不可信输入，
      带 \n 就能凭空造一个"参考资料："出来）。memory_context 那边也会压一次，
      但把这条规矩钉在**最靠里**的那层，它就对所有读者都成立（面板、日志、JSON 全都安全），
      而不是只有走那条注入路径时才安全。
    """
    s = " ".join(str(text or "").split())
    return s[:limit] if limit else s


def build_profile_messages(dialog, known_memories=()):
    """拼出"让模型抽画像"的 messages。纯函数，没有网络。

    :param dialog:         [{"q":..., "a":...}, ...]（= session.dialog 的输出）
    :param known_memories: 已有的长期记忆文本（防重复用 —— 提示词里会告诉模型
                           "这些是事件/事实，别再写进画像"）

    ★ 只喂**最近 MAX_FEED_TURNS 轮**：画像的输入是一整段，不设上限就是"越聊越贵"。
    ★ 为什么要带已有记忆进来：模型看不到 memory.jsonl，不告诉它"这件事已经记过了"，
      它一定会把「用户在做某个项目」再写一遍 —— 那不是模型笨，是我们没告诉它。
    """
    turns = list(dialog or [])[-MAX_FEED_TURNS:]
    convo = "\n\n".join(
        f"用户：{_flat(t.get('q'), MAX_FEED_ANSWER)}\n"
        f"你：{_flat(t.get('a'), MAX_FEED_ANSWER)}"
        for t in turns
    ) or "（这一段还没有对话）"

    known = "\n".join("  · " + _flat(m) for m in (known_memories or []))
    known = known or "（还没有长期记忆）"

    return [
        {"role": "system", "content": PROFILE_SYSTEM},
        {"role": "user",
         "content": f"【已经记在长期记忆里的】\n{known}\n\n【这一段对话】\n{convo}"},
    ]


def parse_profile(raw):
    """把模型输出解析成 [{"slot":..., "value":...}]。

    ★ 任何解析不出来的情况都返回 **[]**（同 memory_store.parse_extraction）——
      画像"宁可漏记"：解析失败时唯一安全的默认值就是"这一段什么都没抽到"。
      绝不猜、绝不从半截 JSON 里救字段。
    ★ **槽位名不在 SLOTS 里的直接丢**（模型会编，而且编得很像样）。
      这条比记忆那边更严：记忆的 kind 错了可以退化成 fact（内容还留着），
      画像的槽位错了**没有安全的地方放** —— 放错的槽位会以错的措辞注入每一轮。
    """
    data = _loads_json_loose(raw)

    if isinstance(data, dict):
        items = data.get("profile")
    elif isinstance(data, list):
        items = data                      # 裸数组也认（同 parse_extraction）
    else:
        items = None
    if not isinstance(items, list):
        return []

    out, seen = [], set()
    for it in items:
        if not isinstance(it, dict):
            continue
        slot = str(it.get("slot") or "").strip()
        value = _flat(it.get("value"))
        if slot not in SLOTS or not value:
            continue
        key = norm_key(value)
        if key in seen:
            continue                      # 同一批里重复的只留一条
        seen.add(key)
        out.append({"slot": slot, "value": value})
        if len(out) >= MAX_PER_EXTRACT:
            break
    return out


def turns_since(dialog_len, sid, wm):
    """这段会话距离上次抽画像**涨了几轮**。纯函数 —— 边界不用起服务就能测。

    :param dialog_len: len(sessions.dialog(uid))
    :param sid:        当前那一段的 sid
    :param wm:         watermark() 的返回值 `{"sid","n_turns"}`，没有就是 {}

    ★ sid 对不上 → 返回**整段长度**，意思是"这一段一条都还没抽过"。
      什么时候会对不上：换了会话，或者**重启过**（`session.select()` 不落盘，
      重启后 current 是按「最后一行过谁」重算的，见 session.py:222-226）。
      ⚠️ **那不是 bug，是安全网**：重启前没抽完的那一段会被补上。
         下次看到"重启后多抽了一次"，别当故障修 —— 修掉它才是丢了这些轮。
    """
    n = max(0, int(dialog_len or 0))
    if not isinstance(wm, dict) or wm.get("sid") != sid:
        return n
    try:
        done = int(wm.get("n_turns") or 0)
    except (TypeError, ValueError):
        return n
    return max(0, n - done)


# ============================================================
#  仓库
# ============================================================
# 一把全局锁保护内存文档和文件 —— 同 session.py / memory_store.py：
# 万一有人 new 出两个 store 指向同一个文件，实例锁保护不了它们之间的竞争。
_LOCK = threading.Lock()


def _now_str():
    """人看得懂的时间戳。跟 turns.jsonl 的 ts 同一种格式（也是 source_turn 的格式）。"""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _leaf(block, slot, create=False):
    """按点号路径取那个槽位的列表。

    `create=False`：只读，缺任何一层就返回 []（**不动 block**）。
    `create=True` ：把缺的层级建出来 —— 面板和 JSON 都希望看到整齐的形状。

    ★ 只认 SLOTS 里的路径，别的键（比如 `_watermark`）它碰都不碰 ——
      这就是为什么水位线可以跟槽位放在同一个 uid 块里而不打架。
    """
    parts = slot.split(".")
    node = block
    for p in parts[:-1]:
        nxt = node.get(p)
        if not isinstance(nxt, dict):
            if not create:
                return []
            nxt = {}
            node[p] = nxt
        node = nxt
    leaf = node.get(parts[-1])
    if not isinstance(leaf, list):
        if not create:
            return []
        leaf = []
        node[parts[-1]] = leaf
    return leaf


def _put_leaf(block, slot, leaf):
    """把整个槽位换成 `leaf`；`leaf` 是空的就把这一支**摘掉**。

    ★ 摘干净（不留 `{"identity": {}}` 这种空壳）是为了**文件的可读性**：
      这个文件的读者是人，一个空组会让人以为里面还有东西。
    ★ 从 `SLOTS` **推导**组的名字，不手写一份 —— 加一个槽位时不该还要记得改第二个地方。
    """
    parts = slot.split(".")
    node = block
    for p in parts[:-1]:
        nxt = node.get(p)
        if not isinstance(nxt, dict):
            if not leaf:
                return
            nxt = {}
            node[p] = nxt
        node = nxt
    if leaf:
        node[parts[-1]] = leaf
    else:
        node.pop(parts[-1], None)
        if len(parts) == 2 and not node:
            block.pop(parts[0], None)


_GROUPS = tuple(sorted({s.split(".")[0] for s in SLOTS}))


def _clean_entry(e):
    """坏条目 → None（读盘时用）。缺 id 或 value 的条目在面板和删除里都是死的。"""
    if not isinstance(e, dict):
        return None
    eid, value = e.get("id"), _flat(e.get("value"))
    if not eid or not value:
        return None
    return {"id": str(eid), "value": value,
            "ts": str(e.get("ts") or ""), "source_turn": e.get("source_turn")}


class ProfileStore:
    def __init__(self, path=PROFILE_PATH):
        self.path = Path(path)
        # 内存真源：{uid: {组: {叶子: [条目...]}, "_watermark": {...}}}
        self._doc = {}
        self._replay()

    # ---------------------------------------------------------------- 读盘
    def _replay(self):
        """启动时把文件读回内存。

        这份文件是**一个 JSON 对象**（不是事件流），所以直接整个 load。
        坏数据就地清掉、**不上抛** —— 半截文件（写一半断电了）不该让整个服务起不来。
        这跟 session.py / memory_store.py 的 replay、跟 log_turn 是同一条规矩：
        **副产品不该把主流程拖下水**。

        ⚠️ 这里**不删**任何"看不懂的键"（比如手工编辑留下的 typo 槽位）——
          它们永远不会被读到，而删掉就是替用户做主毁掉他的数据。
          只清**形状不对的条目**（非 dict / 缺 id / 缺 value），因为它们会让面板炸。
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except FileNotFoundError:
            return                        # 第一次跑，文件还不存在 —— 正常
        except Exception as e:
            print(f"[profile] 读盘失败，从空白画像开始：{e!r}")
            return
        if not isinstance(doc, dict):
            print("[profile] 文件顶层不是一个对象，从空白画像开始")
            return

        for uid, block in doc.items():
            if not isinstance(block, dict):
                continue
            # 先把它**原样**收进来（含看不懂的键、含 _watermark），再逐个槽位清洗 ——
            # 这样"看不懂的东西"是**自动**留着的，不用维护一张白名单。
            clean = {k: v for k, v in block.items() if k not in _GROUPS}
            if not isinstance(clean.get("_watermark"), dict):
                clean.pop("_watermark", None)    # 水位线形状不对就丢（它坏了只是多抽一次）
            for slot in SLOTS:
                es = [e for e in (_clean_entry(x) for x in _leaf(block, slot))
                      if e is not None]
                _put_leaf(clean, slot, es)       # 空的就把这一支摘掉
            self._doc[uid] = clean

    # ---------------------------------------------------------------- 写盘
    def _save(self):
        """把内存文档整体写回文件。

        ★ 为什么是"整体重写"而不是"追加一行"：这份文档每个 uid 只有**一份**，
          JSON 对象的改动没法用追加表达（见文件头）。所以走 memory_store._rewrite
          同一条路：临时文件 + `os.replace` —— 中途崩了也不会只剩半个文件，
          别人看到的要么是旧的全量、要么是新的全量，不存在"删到一半"的中间态。
        ★ 任何失败只打印、不往外抛 —— 同 log_turn：记不住一条画像，
          不该让用户这一轮问答挂掉。
        """
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._doc, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, self.path)
        except Exception as e:
            print(f"[profile] 落盘失败（内存里已经生效，文件没跟上）：{e!r}")

    def _block(self, uid, create=False):
        b = self._doc.get(uid)
        if not isinstance(b, dict):
            if not create:
                return None
            b = {}
            self._doc[uid] = b
        return b

    # ---------------------------------------------------------------- 对外：写
    def add(self, uid, slot, value, source_turn=None) -> str:
        """记一条。返回新条目的 id。

        **槽位名不认识 / value 是空的 / 同一个 uid 下已经有同样一条
        （`norm_key` 归一化后相等）→ 返回 ""**，全都表示"什么都没存"。

        ★ 契约跟 `memory_store.append` **一模一样**（空值和重复都返回 ""）：
          调用方只需要知道"这次到底存进去没有"，不需要第三种含义。
          想知道撞上的是哪条，看下面那行 print（有槽位和 id）。

        ★ **去重跨槽位**（同一个 uid 下，一条归一化过的文本只能出现在**一个**槽位）。
          这里跟记忆那边的 kind 冲突处理是同一个方向（first wins），但理由不同：
            · 记忆里 kind 是**同一句事实的标签**，标签分歧比内容分歧小得多；
            · 画像里槽位是**主张本身** —— 「用户在做海洋 RAG 项目」同时算"关注"又算"硬约束"
              是没有意义的，那不是两个事实，那是一件事被贴了两个标签。
          所以撞上就跳过，保留先写的那条所在的位置。

        ★ **重复时不动已有那条**（不刷新 ts / source_turn）。理由同 memory_store.append：
          一刷新，`add` 就从"只追加"变成"要改已有条目"，而它现在连原子性都靠整体重写兜着。
          "用户最近又确认了一次"这件事由 main_web 那边一行 `applog.log_event` 顶着。

        :param source_turn: 溯源 —— 一般是 logs/turns.jsonl 那一行的时间戳。
        """
        slot = (slot or "").strip()
        value = _flat(value)              # 换行在这里就被压掉（见 _flat 的 docstring）
        if slot not in SLOTS:
            print(f"[profile] 槽位名不认识，跳过：{slot!r}")
            return ""
        if not value:
            return ""
        key = norm_key(value)

        with _LOCK:
            # ★ 去重必须在**锁里**：放锁外就是 TOCTOU —— 两个后台线程同时判"没有"、
            #   然后各写一条。而抽取本来就是后台线程（profile_after_turn /
            #   profile_on_leave），并发是常态不是意外。临界区只有字符串比较，微秒级。
            block = self._block(uid, create=True)
            for s in SLOTS:
                for e in _leaf(block, s):
                    if norm_key(e["value"]) == key:
                        print(f"[profile] 重复，跳过：{value!r}"
                              f"（已在 {s}，id={e['id']}）")
                        return ""
            ev = {"id": uuid.uuid4().hex[:12], "value": value,
                  "ts": _now_str(), "source_turn": source_turn}
            leaf = _leaf(block, slot, create=True)
            leaf.append(ev)
            if len(leaf) > MAX_HISTORY:
                del leaf[0]               # 丢最老的：F1 的「有上限」
            self._save()
        return ev["id"]

    def delete(self, uid, eid) -> bool:
        """按 id 删一条。返回"真删了"还是"根本没这条"（后者**不是错误**）。

        ★ 删掉单值槽位最新那条 = **回滚到上一条** —— 这是 F3 要的"能回滚"，
          不需要另做一套版本机制：生效值本来就定义成"最新那条"。
        """
        with _LOCK:
            block = self._block(uid)
            if block is None or not eid:
                return False
            for slot in SLOTS:
                leaf = _leaf(block, slot)
                keep = [e for e in leaf if e["id"] != eid]
                if len(keep) == len(leaf):
                    continue                  # 这条不在这个槽位里，看下一个
                _put_leaf(block, slot, keep)
                if not any(_leaf(block, s) for s in SLOTS):
                    # 一个槽位都不剩了：把 uid 块**整个摘掉**（别在文件里留空壳，
                    # 那会让面板上出现一个什么都没有的人）
                    self._doc.pop(uid, None)
                self._save()
                return True
            return False

    # ---------------------------------------------------------------- 对外：读
    def effective(self, uid) -> dict:
        """给**注入**用：{槽位: [生效的条目, ...]}，空槽位不出现。

        · 单值槽位 → 最新 1 条；多值槽位 → 最新 `MAX_EFFECTIVE` 条。
        · **顺序按 `SLOTS` 固定**（不是按插入顺序）：顺序稳 = prompt 稳。
          同样的画像每轮拼出来必须逐字一样，否则"回答怎么变了"就多出一个查不出的变量。
        """
        with _LOCK:
            block = self._doc.get(uid)
            if not isinstance(block, dict):
                return {}
            out = {}
            for slot in SLOTS:
                es = [dict(e) for e in _leaf(block, slot)]
                if not es:
                    continue
                out[slot] = es[-MAX_EFFECTIVE:] if slot in LIST_SLOTS else es[-1:]
            return out

    def keys(self, uid) -> set:
        """给「**记忆让路**」用：生效值的 `norm_key` 集合。

        `main_web.memory_context` 拿它把召回的命中里"已经在画像里"的那几条滤掉 ——
        同一条事实不该在同一个 system 提示词里出现两次（一次当画像、一次当记忆）。
        比的是**生效的那些**，不是全部历史：只有会真的被注入的才需要让路。
        """
        return {norm_key(e["value"])
                for es in self.effective(uid).values() for e in es}

    def entries(self, uid) -> list:
        """给**面板**用：**全部**条目（含历史），带 `effective` 标记。

        一条 = `{"slot","label","id","value","ts","source_turn","effective"}`，
        顺序按 `SLOTS`（同类挨着），每个槽位内**新的在前**。

        ★ 为什么不只给生效的那些：面板要能**回滚** —— 用户得看见"上一条是什么"，
          才敢删掉现在这条。全给 + 标出哪条生效，同一份数据既回答了"现在是什么样"
          又回答了"删了会变成什么样"。
        """
        eff = self.effective(uid)
        eff_ids = {e["id"] for es in eff.values() for e in es}
        with _LOCK:
            block = self._doc.get(uid)
            if not isinstance(block, dict):
                return []
            rows = []
            for slot in SLOTS:
                for e in reversed(_leaf(block, slot)):
                    rows.append({"slot": slot, "label": SLOT_LABELS.get(slot, slot),
                                 "id": e["id"], "value": e["value"],
                                 "ts": e["ts"], "source_turn": e.get("source_turn"),
                                 "effective": e["id"] in eff_ids})
            return rows

    # ---------------------------------------------------------------- 对外：水位线
    def watermark(self, uid) -> dict:
        """`{"sid": 上次抽的那一段, "n_turns": 抽的时候它有几轮}`；没有就是 {}。

        ★ 它只是**限流器**（"别每一轮都抽"），不是"哪些轮已经抽过"的精确账本 ——
          真正喂给模型的内容永远是"这一段最近 N 轮"（见 build_profile_messages）。
          做成精确账本要多存一堆状态，而收益只是少喂几轮旧对话。
        """
        with _LOCK:
            block = self._doc.get(uid)
            wm = block.get("_watermark") if isinstance(block, dict) else None
            return dict(wm) if isinstance(wm, dict) else {}

    def set_watermark(self, uid, sid, n_turns):
        """记下"抽到哪了"。

        ⚠️ **只在抽取成功之后调**。失败就让它下一轮重试 —— 失败时推水位线
           = 安静地跳过这段时间的话，而"抽失败"和"这一段本来就没东西可抽"
           （`{"profile": []}`）在结果上长得一模一样，推了水位线就再也补不回来了。
        """
        with _LOCK:
            self._block(uid, create=True)["_watermark"] = {
                "sid": sid or "", "n_turns": int(n_turns or 0), "ts": _now_str(),
            }
            self._save()
