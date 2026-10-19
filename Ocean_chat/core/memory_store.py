# -*- coding: utf-8 -*-
"""
memory_store.py —— E2 长期记忆（写入）+ E3 长期记忆（**召回**）。

【它解决什么问题】
会话（session.py）只管"这一段对话" —— 而且它会**一直留着**：
24 小时自动过期 2026-10-12 就被删掉了（session.py:32-37，理由是它只删不保）。
⚠️ 改过这行话先说清楚：**记忆的"跨会话仍然成立"跟"会话会不会过期"没关系**。
  就算会话永不过期，"这一段里说过的话"和"关于这个人的事实"也仍然是两码事 ——
  前者要用户点开某一段才看得到，后者**每一轮都该在场**（这正是 F 阶段画像做的事）。
有些事用户只说了一遍，**跨会话仍然成立**：「我在做海洋方向的毕设」「我的显卡只有 4GB」。
这些属于**这个人**，不属于那一段对话。

【E2 阶段"只写不读"的记录（2026-10-08 起，2026-10-13 结束）】
当时定的规矩是「**写入保守，读取渐进**」：先只写、**不注入 prompt**，跑几天，
`cat logs/memory.jsonl` 看它到底记了什么，观察完才谈开读取。理由是两类风险性质不同：
  · 检索改错了 → 重跑尺子就知道；
  · 记忆记错了 → 它会污染**之后每一次**回答，而且**答案看起来完全正常**
    （跟 B-11「静默降级」同一类危险，但更隐蔽 —— 静默降级至少还能 grep 日志，
     一条错记忆是"记得理直气壮"的）。
观察期实际结果：5 天记了 4 条，0 条重复、0 条把知识库能查的记进来、0 条当场坏掉
⇒ 这一关过了，才有下面这段。

【★ E3：开读取，但读取只有一条路 + 一道阈值闸门】
  · **唯一的读取入口是 recall()**。谁都不许绕过它去 list()/扫文件拼记忆 ——
    "有的路有记忆、有的路没有"是查不出来的病（test_memory.py 第 9 节用 AST 钉着这条）。
  · **无条件召回，不做成工具让路由决定**：路由只会在"它已经怀疑有记忆"时才去查，
    而「帮我把之前说的那个参数算一下」里一个信号都没有 → 做成工具等于这类情况永远漏召回。
    代价是多数轮次里这段是噪声，所以 **top_n 小、阈值必须标定**（见 RECALL_MIN_SCORE）。
  · 路线图那条判断不变：**误召回比漏召回更糟** —— 宁可漏，也不往 prompt 里塞一条可疑的。
    把关的从这个"工具"换成了"阈值"，不是把把关取消了。

【存哪：logs/memory.jsonl】
  · **不建 Milvus collection** —— 记忆只有几百条，用不上向量索引；而 Milvus-Lite 是
    **单进程独占锁**，项目已经被它坑过好几次（网页开着就跑不了尺子，测试甚至不能
    `import main_web`）。为几百条记忆再给自己加一道锁，不值。
    E3 的召回就是拿 numpy 在内存里算点积（几百条 × 512 维，毫秒级）—— 现在兑现了。
    ⚠️ **向量不落盘**：这个文件的读者是人（E2 的验收方式就是 `cat` 它），
      每行塞 512 个浮点数就把这个性质毁了。向量只活在内存缓存里，重启后按需重算。
  · **不用 SQLite / Redis** —— 理由同 session.py：引依赖 = 引故障面。
  · 一行一条，**一行 = 一条还活着的记忆**。
    ⚠️ 跟 session.py 的"只追加、不重写"**故意不一样**：那个文件的读者是程序，
      这个文件的读者是**人**（E2 的验收方式就是 `cat` 它）。
      删一条却留一行墓碑，看的人只会莫名其妙。增是追加、删是整体重写（很少发生）。

★ 本模块是**纯模块**：不 import main_web、不连 Milvus、不加载模型、不读环境变量。
  理由跟 session.py / context_builder.py / agent_tools.py 一模一样 ——
  Milvus-Lite 的单进程锁让"测试不能 import main_web"，所以记忆这件事必须自己站得住，
  test_memory.py 才能直接 `import memory_store`，不起服务、不占锁。

  ⚠️ 但**模型调用不在这个文件里**：本模块只负责"该问什么"（build_extract_messages）
    和"问回来的东西怎么解析"（parse_extraction），真正发请求的是 main_web.py。
    这样切割的理由同 context_builder.py：**这两个纯函数才是要被反复测的部分**，
    而它们不需要网络就能测。

尺子：test_memory.py（纯逻辑，加载模型的一律不碰）+ eval_recall.py（对真 bge 标定阈值，
并当 E3 的 20 组召回标准答案）。
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

# ★ E3 才用上：召回就是"几百条 × 512 维的点积"。numpy 不属于文件头禁的那四样
#   （不 import main_web、不连 Milvus、不加载模型、不读环境变量）—— 它只是个数
#   学库，import 一下几毫秒，test_memory.py 照样能直接 import 本模块。
import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # ★ 项目根（本文件住在 core/ 里）
MEMORY_PATH = ROOT / "logs" / "memory.jsonl"

# 一条记忆的类别。★ **定死枚举**，不让模型自由发挥 ——
# 理由跟路线图 F2「画像槽位先定死」一样：自由格式会让"抽得对不对"无从判定，
# 也让人工写标准答案的尺子没法写（标准答案得有个固定的形状才能比）。
KINDS = ("fact", "goal", "constraint", "correction")

# 一轮最多记几条。**保守**是这一版的主基调：模型偶尔会把一轮话拆成七八条，
# 与其写进去一堆边角料让一周后的观察变糊，不如先卡住上限。
MAX_PER_TURN = 3

# 喂给抽取模型时，回答截到多长。
# 抽取要的信息几乎全在**用户那句话**里（"我在做海洋方向的毕设"），回答只是提供语境
# （"那它呢"这种指代得靠回答才看得懂）。所以截断损失很小，但省下的 token 很实。
MAX_ANSWER_CHARS = 800

# ============================================================
#  E3 召回的两个数 —— 阈值是这一版**唯一的防线**
# ============================================================
# 一轮最多注入几条。**无条件召回**意味着多数轮次里这段跟当前问题没关系，
# 所以条数必须小：多一条就是多一句可能被小模型硬塞进回答的噪声。
RECALL_TOP_N = 3

# ★ 这是 E3 里**唯一必须对真 bge 标定的数**，不许拍脑袋。
#   ⚠️ 一个反直觉的事实：bge-small-zh-v1.5 的余弦分**不围绕 0 分布** ——
#      两句毫不相关的中文常年也在 0.3~0.5，所以"0.5 看着挺高"是错觉。
#      写低了不会报错，只会安安静静地把无关记忆当既成事实塞进每一轮回答
#      （B-11 那一类：答案看起来完全正常）。
#   标定方法：跑 eval_recall.py（20 组手写标准答案 = 12 正 8 负）。
#
#   ★ 2026-10-13 实测（eval_recall.py，bge-small-zh-v1.5）：
#       正样本里 top1 最低的一条：0.448  「我想在本地部署个模型，有什么建议」
#       负样本里 top1 最高的一条：0.788  「海洋遥感是什么」 ← 记忆「用户是做海洋遥感方向的」
#     ⇒ **没有哪条阈值能把两组分开**（0.788 > 0.448，是倒挂，不是差一点）。
#       原因不是阈值定得不好：**语义相似度天然分不出"他在问这个领域"和"他的事实是这个领域"**。
#       所以这一版不是"找分界点"而是"选代价"，逐条试出来的表（合计 = 正命中 + 负不误召回）：
#         0.40 → 11/12 正、4/8 负（合计 15）     0.55 → 7/12、1/8（14）
#         0.45 → 11/12、6/8（合计 17）           0.65 → 5/12、1/8（12）
#         0.50 → 10/12、1/8（合计 17）  ← 取这个  0.80 → 2/12、0/8（10，等于这功能没做）
#       0.45 和 0.50 并列 17；取 0.50 是**同分时选误召回少的那条**
#       （跟路线图那句「误召回比漏召回更糟」的方向一致）。
#     ⇒ 已经接受的代价，写在这儿，别下次重新震惊：
#         · 接受的误召回 1 条：「海洋遥感是什么」会带出「用户是做海洋遥感方向的」。
#           为什么能接受（★ 跟路线图那句话是**反的**，所以理由要写死）：错记忆才污染回答，
#           这条是**真**的；而且 prompt 里有第二道闸「与本次问题无关就直接无视」。
#         · 已知会漏 2 条（**不是**回归，别去"修"）：「我想在本地部署个模型，有什么建议」
#           （那条记忆只拿到 0.400，排最后 —— 换个说法说"电脑/显卡"就能召回到，这是 bge-small
#           的措辞敏感度，不是逻辑错）、「简历怎么写才好」（0.473）。
#     ⚠️ 重校时要看的不是"分数变没变"，是**这张表变没变**：把 eval_recall.py 再跑一遍，
#        正样本命中低于 9/12 或误召回多于 1 条，就是回归。
RECALL_MIN_SCORE = 0.50


# ============================================================
#  抽取提示词 —— ★ 整个 E2 里**唯一有难度**的地方
#
#  技术实现（落盘、解析、去重）都是体力活，真正决定这套东西能不能用的是这段话。
#  ⚠️ 改它之前先想清楚：它错了不会报错，只会**安安静静地记错东西**。
# ============================================================
EXTRACT_SYSTEM = """你从一轮问答里挑出【用户本人明确说过的、以后还用得上的信息】，写成记忆条目。

只记这四类（kind 只能取这四个值）：
  fact       —— 用户的身份 / 背景 / 处境         例子：「我在做海洋方向的毕设」
  goal       —— 用户的长期目标 / 正在做的事      例子：「我要把这个 RAG 项目做完」
  constraint —— 硬约束                           例子：「我的显卡只有 4GB」
  correction —— 用户在纠正你                      例子：「不对，我说的 X 是指 Y」

下面这些**一条都不要记**：
  · 知识库里能查到的知识（「温跃层是什么」这种）—— 那是知识库的活，记了是白占地方
  · 这一轮的答案本身
  · 你自己从问题里**推测**出来的（用户没说，就是你猜的）
  · 寒暄、感谢、语气词

⚠️ 大部分轮次里正确的答案是**空数组**，这是正常且常见的，不要为了"有产出"硬凑。
   该不该记只有一个判据：**用户以后提到它，会让你答得更好吗？**
   宁可漏记，也不要记错 —— 记错的信息会污染以后每一轮回答，而用户看不出来。

只输出 JSON，不要任何别的话：
{"memories": [{"text": "一句话，以后单独拿出来也看得懂（用「用户」指代，不要用他/她）", "kind": "fact"}]}

最多 3 条。没有就给 {"memories": []}。"""


def build_extract_messages(question, answer):
    """拼出"让模型抽记忆"的 messages。纯函数，没有网络。

    :param question: 用户这一轮问的原话
    :param answer:   模型这一轮的回答（截断到 MAX_ANSWER_CHARS，只为提供语境）

    ★ 为什么 user 那一句要带上回答：用户说的话常常是**指代性的**
      （「那它呢」「这个也不行」），单看那句话根本判不出在说什么。
      但提示词里已经写明"只记用户说的"，所以带回答进来不会把答案本身记下来。
    """
    answer = (answer or "")[:MAX_ANSWER_CHARS]
    return [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"用户问：{question}\n\n你当时的回答：{answer}"},
    ]


def _loads_json_loose(raw):
    """从模型的原始输出里抠出 JSON；抠不出来返回 None。

    要容忍的三种情况**都是模型的实际行为，不是假想**（跟 agent_tools 里
    "不用 eval 实现计算器"是同一种态度：模型输出是不可信输入，边界要自己兜住）：
      · 外面套了 ```json 围栏；
      · 前后带了废话（「好的，这是提取结果：{...}」）；
      · 直接吐裸数组（省掉了 {"memories": ...} 那一层）。
    """
    if not raw:
        return None
    s = str(raw).strip()

    # 1) 剥 markdown 围栏
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    # 2) 整段就是 JSON
    try:
        return json.loads(s)
    except Exception:
        pass

    # 3) 前后有废话：按**最外层**的一对括号抠一段再试。
    #    先 {…} 再 […]：正常形状是带 memories 的对象，优先按它抠。
    for op, cl in (("{", "}"), ("[", "]")):
        i, j = s.find(op), s.rfind(cl)
        if 0 <= i < j:
            try:
                return json.loads(s[i:j + 1])
            except Exception:
                continue
    return None


def parse_extraction(raw):
    """把模型输出解析成 [{"text":..., "kind":...}]。

    ★ 任何解析不出来的情况都返回 **[]** —— 记忆是"宁可漏记"的东西，
      解析失败时唯一安全的默认值就是"这一轮什么都没记住"。
      绝不猜、绝不从半截 JSON 里救字段：救出来的东西没人验过，而它会一直留着。
    """
    data = _loads_json_loose(raw)

    if isinstance(data, dict):
        items = data.get("memories")
    elif isinstance(data, list):
        items = data                      # 裸数组也认（见 _loads_json_loose 第 3 种情况）
    else:
        items = None
    if not isinstance(items, list):
        return []

    out, seen = [], set()
    for it in items:
        if isinstance(it, str):
            # 模型偶尔把条目写成裸字符串 —— 内容照样是好的，kind 退回默认值
            text, kind = it, "fact"
        elif isinstance(it, dict):
            text = it.get("text") or ""
            kind = it.get("kind") or ""
            # 认不出来的 kind 归到 fact：**内容比标签值钱**。
            # 因为标签错了好歹还看得见（cat 的时候一眼就发现），内容丢了这个就没了。
            kind = kind if kind in KINDS else "fact"
        else:
            continue

        text = str(text).strip()
        if not text or text in seen:
            continue                      # 空的丢掉；同一批里重复的只留一条
        seen.add(text)
        out.append({"text": text, "kind": kind})
        if len(out) >= MAX_PER_TURN:
            break
    return out


# ============================================================
#  仓库
# ============================================================
# 一把全局锁保护内存列表和文件 —— 同 session.py：万一有人 new 出两个 store
# 指向同一个文件，实例锁保护不了它们之间的竞争。
_LOCK = threading.Lock()


def _now_str():
    """人看得懂的时间戳。跟 turns.jsonl 的 ts 同一种格式（也是 source_turn 的格式）。"""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _l2norm(mat):
    """按行做 L2 归一化 —— 让点积**就是**余弦，阈值才有稳定含义。

    为什么明知传进来的向量已经归一化了还要再做一遍：
    ① 幂等，做与不做对正确输入零影响（几行代码的成本）；
    ② 它挡住的是"哪天换了个没归一化的编码器 → 所有分数整体漂移、RECALL_MIN_SCORE
       悄悄失效"这种最难查的坏法 —— 而那正是 B-11 那一类：不报错，只是慢慢变味。
    零向量特殊处理（除 0 得 nan，nan 一旦混进排序就会得出看似正常的结果）。
    """
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return mat / n


def norm_key(text) -> str:
    """去重用的比较键：**只抹掉"同一句话的不同写法"，绝不抹掉语义**。

    `" ".join(text.split())` 一次干完三件事：去首尾空白、把中间连续空白折成一个空格、
    顺带把全角空格（U+3000）也当空白（`str.split()` 不带参数时认所有空白字符）。
    再 `.lower()` 抹掉 ASCII 大小写（"4GB" / "4gb" 是同一条）。

    ★ 故意**不做**的两件事，都是"宁可漏、不可错"：
      · 不把空格整个删掉 → 「4GB 显存」和「4GB显存」算**两条**。
        漏一个重复只是文件里多一行、看得见；合错了是**静默丢数据**，看不见。按看得见的那边出错。
      · 不动标点、不做同义改写、**不算相似度** —— 理由就是下面这三个实测数。
    ★ 与 session.py `append_turn` 那条去重守卫**故意的不同**：那边是 `==` 逐字比，
      因为它的生产者是浏览器（表单重发是**字节级**一样的）；这里生产者是**模型**，写法会飘。
    ★ 2026-10-14 实测：真实库里 6 条记忆两两算余弦（bge-small-zh，跟线上同一个编码器）——
        0.775  「用户正在写毕业论文」/「用户即将毕业，正在找工作」  ← 文本不同，**是两件事**
        0.615  「用户正在写毕业论文」/「用户下周要参加答辩」        ← 文本不同，**是两件事**
        1.000  「用户的电脑只有 4GB 显存」× 2                    ← ★ 唯一的真重复，逐字相同
      0.775 比召回标定里正样本的最低分（0.448）还高 —— 也就是说"两件不同的事"在向量空间里
      比"一条该被召回的命中"还要像。**所以这里碰都不能碰语义**：上向量去重 = 把
      「正在写毕业论文」和「正在找工作」合成一条 = 悄悄丢数据。要治那一类得上真模型判一句，
      成本是另一个量级，不是这一版的事。
    """
    return " ".join((text or "").split()).lower()


class MemoryStore:
    def __init__(self, path=MEMORY_PATH):
        self.path = Path(path)
        self._items = []                  # 内存真源：[{id,uid,text,kind,ts,source_turn}, ...]
        # E3：向量缓存 {id: (当时的文本, 向量)}。
        # ★ 为什么连文本一起存：这是**失效判据** —— 文本变了的缓存必须重算。
        #   现在没有"改记忆"的入口，但缓存的有效性不该依赖"现在没有某个功能"。
        # ★ 为什么不落盘：见文件头（jsonl 的读者是人）。重启后重算一遍就是了。
        self._vec = {}
        self._replay()

    # ---------------------------------------------------------------- 读盘
    def _replay(self):
        """启动时把文件读回内存。

        一行 = 一条记忆（不是事件流），所以直接照着建列表即可。
        坏行跳过、不上抛 —— 半截文件（写一半断电了）不该让整个服务起不来。
        这跟 session.py 的 replay、跟 log_turn 是同一条规矩：
        **副产品不该把主流程拖下水**。
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(ev, dict) or not ev.get("id") or not ev.get("text"):
                        continue          # 缺 id/text 的行 = 坏行，删都删不了，别收进来
                    self._items.append({
                        "id": ev["id"],
                        "uid": ev.get("uid", ""),
                        "text": ev["text"],
                        "kind": ev.get("kind") if ev.get("kind") in KINDS else "fact",
                        "ts": ev.get("ts", ""),
                        "source_turn": ev.get("source_turn"),
                    })
        except FileNotFoundError:
            pass                          # 第一次跑，文件还不存在 —— 正常
        except Exception as e:
            print(f"[memory] replay 失败，从空白记忆开始：{e!r}")

    # ---------------------------------------------------------------- 写盘
    def _write_line(self, ev):
        """追加一行。任何失败只打印、不往外抛 —— 同 log_turn：
        记不住一条记忆，不该让用户这一轮问答挂掉。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[memory] 落盘失败（不影响本次问答）：{e!r}")

    def _rewrite(self):
        """把内存里的条目整体重写回文件（**只有 delete 走这条路**）。

        用"写临时文件 + os.replace"而不是直接覆写：中途崩了也不会只剩半个文件 ——
        os.replace 在同一磁盘上是**原子**的，别人看到的要么是旧的全量、要么是新的全量，
        不存在"删到一半"的中间态。
        """
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for m in self._items:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except Exception as e:
            print(f"[memory] 重写失败（内存里已经生效，文件没跟上）：{e!r}")

    # ---------------------------------------------------------------- 对外
    def append(self, uid, text, kind, source_turn=None) -> str:
        """记一条。返回新条目的 id。

        **text 是空的、或者这个 uid 已经有同样一条（`norm_key` 归一化后相等）→ 返回 ""**，
        两种都表示"什么都没存"。

        ★ 为什么重复返回 "" 而不是"已有那条的 id"：返回值现在只有"存了 / 没存"两种含义，
          加第三种（"这条等于那条"）就得让每个调用方都多认一种情况，而它们全都只需要知道
          "这次到底存进去没有"。需要知道撞上的是哪条 —— 看下面那行 print（有 id 和 kind）。

        ★ **first wins**：文本相同但 kind 不同（`constraint` / `fact`）算重复，
          **保留先写的那条**，后写的连文本都不进。标签分歧比内容分歧小得多，
          不值得为它开一个"改已有条目"的口子（那会让 append 从"只追加"变成"要重写整个文件"）。

        ★ **重复时不动已有那条**（不刷新 ts / source_turn）。代价见文件头旁边的 norm_key：
          "用户最近又说过一次"这个信息进不了 memory.jsonl，用 main_web 那边一行
          `applog.log_event` 顶着。等 F 阶段做画像时效时再决定要不要给它一个字段。

        :param uid:         归属 —— E1 那个长期身份。**这条记忆是谁的。**
                            单人 demo 里它是个不变量，但归属键必须现在就写对，
                            否则 E3 一开读取就是"谁都能读到别人的"。
        :param source_turn: 溯源 —— 一般是 logs/turns.jsonl 那一行的时间戳。
                            路线图「共同风险」第 3 条要求"一切可查可删，每条记忆能
                            追到原始那一轮"，这个字段就是那根线头。
        """
        text = (text or "").strip()
        if not text:
            return ""
        key = norm_key(text)
        ev = {
            "id": uuid.uuid4().hex[:12],
            "uid": uid,
            "text": text,
            "kind": kind if kind in KINDS else "fact",
            "ts": _now_str(),
            "source_turn": source_turn,
        }
        with _LOCK:
            # ★ 去重必须在**锁里**，两个理由：
            #   ① 比字符串是微秒级 —— 放锁里不违反 E3 那条"编码必须在锁外"。
            #      那条防的是一次 bge 调用几十毫秒、把后台线程里的 append 全堵住；
            #      这里几微秒，临界区长度没变。
            #   ② 放锁外就是 TOCTOU：两个后台线程同时判"没有"、然后各写一条 ——
            #      而去重最需要防的恰恰是**并发**写进来的第二份（E2 的抽取本来就是后台线程）。
            for m in self._items:
                if m["uid"] == uid and norm_key(m["text"]) == key:
                    print(f"[memory] 重复，跳过：{text!r}"
                          f"（已有 id={m['id']}，kind={m['kind']}）")
                    return ""
            self._items.append(ev)
            self._write_line(ev)
        return ev["id"]

    def list(self, uid=None) -> list:
        """列出记忆（给 uid 就只列他的）。返回**副本** —— 调用方随手改不该动到真身。"""
        with _LOCK:
            return [dict(m) for m in self._items
                    if uid is None or m["uid"] == uid]

    def recall(self, uid, query, encode, top_n=RECALL_TOP_N, min_score=RECALL_MIN_SCORE) -> list:
        """按语义召回这个 uid 最相关的 top_n 条记忆 —— **E3 唯一的读取入口**。

        :param uid:    只在**这个人的**记忆里找。归属键 —— 这里错了就是"谁都能读到别人的"。
        :param query:  一般就是用户这一轮的原话。空的/纯空白直接返回 []
                       （编码空串是白算一个没有意义的向量）。
        :param encode: 编码器，**注入**进来。形状 (list[str]) -> [N, 512]（同 get_batch_embedding）。
                       ★ 为什么不在这个文件里自己 import 模型：本模块是纯模块（见文件头），
                         自己加载 bge 就等于 test_memory.py 再也不能直接 import 它；
                         而且那样"测排序和阈值"要先下模型、等几秒 —— 边界情况就没人愿意测了。
        :param top_n:  最多返回几条。
        :param min_score: 低于它的不要；**>= 才算命中**（闭区间，好写好测）。
        :return: [{"id","uid","text","kind","ts","source_turn","score"}, ...] 按 score 降序；
                 同分按**文件里的先后**（稳定排序 → 结果可复现，不是随机的）。
                 score **不四舍五入** —— 留痕、复核、以后重校阈值都靠原始值。

        失败一律退成 []：记忆是"宁可漏"的东西 —— 这一轮没有记忆，回答只是不够贴心；
        塞一条错的进去，它会污染答案而**答案看起来完全正常**。所以：
          · 没有候选 / 都不够像 → []（这是正常结果，不是错误）
          · encode 抛错 / 返回行数不对 → [] **并打一行**
            （B-11：兜底必须自报家门。静默吞掉的症状跟"这一轮本来就没相关记忆"长得一模一样）
        """
        # ① 门卫。空 query 连编码都不做。
        query = (query or "").strip()
        if not uid or not query or top_n <= 0:
            return []

        # ② 锁里拿候选，顺手把缓存里"已经死掉的 id"清掉（删过的不该一直占着）。
        with _LOCK:
            ids = {m["id"] for m in self._items}
            self._vec = {k: v for k, v in self._vec.items() if k in ids}
            cached = dict(self._vec)
            live = {m["id"]: dict(m) for m in self._items if m["uid"] == uid}
        if not live:
            return []

        # ③ **锁外**编码。★ 这是本方法最要紧的纪律：一次 bge 编码几十毫秒，
        #    握着 _LOCK 做就等于把后台线程里那些 append 卡住 ——
        #    那把锁保护的是"内存列表和文件"，不是"模型"。
        #    query 和"缺的文本"合在**一次** encode 里：模型调用一次就是一次开销；
        #    而 query 永远不可能命中缓存（每轮都不一样）。
        need = [(mid, m["text"]) for mid, m in live.items()
                if mid not in cached or cached[mid][0] != m["text"]]
        try:
            vecs = _l2norm(np.asarray(encode([query] + [t for _, t in need]), dtype="float32"))
        except Exception as e:
            print(f"[memory] 召回编码失败（这一轮不召回记忆）：{e!r}")
            return []
        if vecs.shape[0] != len(need) + 1:
            # 编码器没守约定（比如它偷偷把输入去重了）。宁可当没有记忆，也**绝不能**按下标错配 ——
            # 错配的后果是"分数是 A 的、文本是 B 的"，而后面的判断看起来全都正常。
            print(f"[memory] 编码器返回行数不对（要 {len(need) + 1}，给了 {vecs.shape[0]}），这一轮不召回")
            return []
        q_vec = vecs[0]
        # 连"编码时用的文本"一起带着走：回写时要靠它判断这一条在编码期间有没有被改过。
        fresh = [(mid, text, vec) for (mid, text), vec in zip(need, vecs[1:])]

        # ④ 回写缓存（再进一次锁）。只写"现在还在、且文本没变"的 ——
        #    编码那几十毫秒里，这条记忆可能已经被删了。
        with _LOCK:
            alive = {m["id"]: m for m in self._items}
            for mid, text, vec in fresh:
                cur = alive.get(mid)
                if cur is not None and cur["text"] == text:
                    self._vec[mid] = (text, vec)
            snaps = [(dict(m), self._vec[mid][1]) for mid, m in alive.items()
                     if m["uid"] == uid and mid in self._vec
                     and self._vec[mid][0] == m["text"]]

        # ⑤ 打分：纯计算，不占锁。向量都归一化过，所以点积**就是**余弦。
        if not snaps:
            return []
        scores = np.stack([v for _, v in snaps]) @ q_vec
        hits = []
        for (meta, _), s in zip(snaps, scores):
            if float(s) >= min_score:
                meta["score"] = float(s)
                hits.append(meta)
        # 稳定排序：同分保持**文件里的先后**（snaps 原来就是按文件顺序建的），结果可复现。
        hits.sort(key=lambda h: -h["score"])
        return hits[:top_n]

    def delete(self, mid) -> bool:
        """按 id 删一条。返回"真删了"还是"根本没这条"（后者不是错误）。"""
        with _LOCK:
            keep = [m for m in self._items if m["id"] != mid]
            if len(keep) == len(self._items):
                return False
            self._items = keep
            # E3：删了就得忘。recall 里本来也会清理死掉的 id，但那要等下一次召回 ——
            # 一行成本，让"删掉的东西立刻不再存在"成为局部真相（少一个要想的地方）。
            self._vec.pop(mid, None)
            self._rewrite()
            return True
