# Agent / ReAct 手册

> 配套：`代码路线图.md` §3.5（`agent_loop` 的调用位置）、`项目知识点_时间线.md` G1~G2。
> 本文分四块：**ReAct 是什么 → 最小框架代码 → 逐行映射到本项目 → 八个（其实是十个）exit**。

---

## 一、ReAct 是什么

**ReAct = Reason + Act**（Yao et al., 2022）。

原始形态是一个**交替循环**：

```
Thought:   我需要先查温跃层的定义。
Action:    search[温跃层 定义]
Observation: 温跃层是海水温度随深度急剧下降的水层……
Thought:   定义有了，但用户问的是"多深"，得再查一次。
Action:    search[温跃层 深度 范围]
Observation: 一般出现在 100~1000 m……
Thought:   够了。
Final Answer: ……
```

三个符号：

| 符号 | 含义 | 谁产生 |
|---|---|---|
| **Thought** | 当前该干什么 | 模型 |
| **Action** | 调用什么、参数是什么 | 模型 |
| **Observation** | 工具返回了什么 | **环境（你的代码）** |

### 为什么它有用

单次「读题 → 答」有个根本问题：**模型不知道自己的知识够不够**。
ReAct 把"够不够"变成一个**可以观察到的事实**——查到东西就没有，没查到就再查。

用本项目的原话：**先取数 → 再看够不够 → 够了再生成**。

### 它治的是什么病

| 病 | 普通 RAG | ReAct |
|---|---|---|
| 一次检索不中，硬答 | ✅ 会 | ❌ 还能再查 |
| 一次检索中了，但资料不全 | ✅ 会 | ❌ 还能读全篇 |
| 需要先算再答 | ❌ 算不了 | ✅ 调计算器 |
| 问题本身有歧义 | ❌ 瞎猜 | ✅ 反问用户 |

### 三个经典失败模式（本项目全踩过）

1. **格式崩溃**：小模型不按 `Thought/Action/Observation` 写，自己续写 Observation
2. **无限循环**：同一件事反复查
3. **上下文爆炸**：每步的观察结果都贴回提示词，几步就撑爆

本项目的三条对策，对应见第三节。

---

## 二、最小框架代码（结构化 ReAct）

下面是**通用骨架**，去掉业务细节，保留控制流。可以直接抄去改。

```python
import json

# ---------- 1. 工具分类：决定"执行完还能不能继续" ----------
GATHER = {"search", "read"}          # 取资料
ACTION = {"calc", "convert"}         # 执行动作
LOOP   = GATHER | ACTION             # 只有这些能让循环继续；其余 = 终止信号

MAX_GATHER, MAX_ACTION = 2, 2
BUDGET = 12000                       # 累积上下文预算（字符）

TOOLS = {
    "search":  {"desc": "查资料",   "args": '{"query": "关键词", "top_k": 8}'},
    "read":    {"desc": "读整篇",   "args": '{"title": "标题"}'},
    "calc":    {"desc": "算数",     "args": '{"expression": "3*4"}'},
    "convert": {"desc": "单位换算", "args": '{"value":1,"from_unit":"节","to_unit":"km/h"}'},
    "answer":  {"desc": "直接回答", "args": '{}'},
    "ask":     {"desc": "反问用户", "args": '{"message": "哪一篇？"}'},
}


# ---------- 2. 路由：一次独立的模型调用，只输出 JSON ----------
def route(question, history, obs_summary, llm):
    msgs = [
        {"role": "system", "content": build_router_prompt(TOOLS)},
        {"role": "user",   "content": history},        # 压成 user 侧文本，不装 assistant
        {"role": "user",   "content": obs_summary},    # 第 1 步为空串 → 整段不出现
        {"role": "user",   "content": question},
    ]
    raw = llm(msgs, temperature=0.0, max_tokens=400)
    try:
        d = json.loads(raw)
        if d.get("tool") in TOOLS and isinstance(d.get("args"), dict):
            return d["tool"], d["args"], False
    except Exception:
        pass
    # 兜底：模型没吐出合法 JSON → 关键词规则，并且**必须标记**
    name = "search" if any(h in question for h in OCEAN_HINTS) else "answer"
    return name, {"query": question}, True


# ---------- 3. 执行：只取数，不生成 ----------
def run_tool(name, args):
    """返回 observation dict：{tool, chunks, text, retrieval_path}"""
    if name == "search":
        chunks, ctx, path = rag_pipeline(args["query"], args.get("top_k", 8))
        return {"tool": name, "chunks": chunks, "text": ctx, "retrieval_path": path}
    if name == "read":
        doc = read_document(args["title"])
        return {"tool": name, "chunks": [doc] if doc else [], "text": render(doc), "retrieval_path": ""}
    if name in ACTION:
        try:
            text = PURE[name](**args)               # 报错也不抛，当成观察结果
        except (TypeError, ValueError) as e:
            text = f"工具没执行成功：{e}"
        return {"tool": name, "chunks": [], "text": text, "retrieval_path": ""}
    raise ValueError(f"不是取数工具：{name}")


# ---------- 4. 循环本体 ----------
def react(question, history, llm, guard=None):
    obs, acts, opts, seen = [], [], [], set()
    steps = []
    n_gather = n_action = 0
    exit_reason = "max_rounds"            # ★ 初值 = 兜底，任何 break 都会覆盖它

    for step in range(1, MAX_GATHER + MAX_ACTION + 1):     # ★ for，结构性有界
        # ---- 4.1 路由 ----
        name, args, by_fallback = route(question, history, render_obs(opts), llm)
        if guard:
            name, args = guard(name, args)                 # 额度守卫（如"反问一次"）
        rec = {"step": step, "tool": name, "kind": "", "args_json": json.dumps(args),
               "by_fallback": by_fallback}
        steps.append(rec)
        yield {"type": "route", "step": step, "tool": name}  # 先让用户看见

        # ---- 4.2 判终止（顺序有讲究）----
        if name not in LOOP:
            if not opts:                                    # 第 1 步就这样 → 正常跑完
                yield from passthrough(name, args); return
            rec["kind"] = "stop"; exit_reason = "model_stop"; break

        if by_fallback:
            if not opts: yield from passthrough(name, args); return
            rec["kind"] = "fallback"; exit_reason = "fallback"; break

        key = (name, rec["args_json"])
        if key in seen:
            rec["kind"] = "repeat"; exit_reason = "repeat"; break
        seen.add(key)

        # ---- 4.3 分账：两种步数各封顶 ----
        if name in ACTION:
            if not opts:                                    # 还没料 → 用户就是让算个数
                yield from passthrough(name, args); return
            if n_action >= MAX_ACTION:
                rec["kind"] = "stop"; exit_reason = "max_action"; break
        else:
            if n_gather >= MAX_GATHER:
                rec["kind"] = "stop"; exit_reason = "max_steps"; break

        # ---- 4.4 执行（不生成）----
        try:
            new = run_tool(name, args)
        except Exception:
            if not opts: raise                              # 第 1 步失败 → 抛给上层
            exit_reason = "empty"; break                    # 已有料 → 当作没取到

        if name in ACTION:
            n_action += 1; rec["kind"] = "action"
            acts.append(new); opts.append(new)
            continue                                        # ★ 动作不占取数步数

        n_gather += 1; rec["kind"] = "gather"
        if not new["chunks"]:
            exit_reason = "empty"; break
        obs.append(new); opts.append(new)
        rec["n_chunks"] = len(new["chunks"])

        if sum(len(c["text"]) for o in obs for c in o["chunks"]) >= BUDGET:
            exit_reason = "budget"; break

    # ---- 4.5 收尾：全程只生成一次 ----
    if steps:
        steps[-1]["exit"] = exit_reason                     # ★ 落进日志的唯一线索
    context, chunks = merge(obs, BUDGET - len(render_actions(acts)))
    if acts:
        context = render_actions(acts) + "\n\n" + context   # ★ 算好的数放**前面**
    yield from generate(question, context if (obs or acts) else None)
```

### 这段骨架里，每一处 `★` 都对应一个真踩过的坑

| 写法 | 不这么写会怎样 |
|---|---|
| `for` 而不是 `while` | 一个不断换算式子的模型能一直转，每轮一次付费调用 |
| `exit_reason` 有初值 | 循环跑满时没有记录，跟"模型说够了"分不开 |
| 兜底必须标记 `by_fallback` | 页面看着像模型选的，实际是关键词规则替它选的 |
| 动作 `continue` 不占取数步数 | 取数 2 步被动作吃掉 1 步 |
| 第 1 步动作原样透传 | `AGENT_LOOP=False` 时行为变了（不变式被破坏） |
| 动作块放资料**前面** | 模型从头读，算好的数落在 12k 之后等于没给 |
| 只在最后生成一次 | 两批资料各生成一遍，缝出两份语气不同的答案 |

---

## 三、逐行映射到本项目

| 骨架 | 本项目 | 位置 |
|---|---|---|
| `TOOLS` | `TOOLS` + `build_router_prompt` | `main_web.py:436` / `515` |
| 工具分类 | `GATHER_TOOLS` / `ACTION_TOOLS` / `LOOP_TOOLS` | `main_web.py:611-619` |
| `route()` | `route_tool`（+ `_router_history_block` / `_router_observation_block`） | `899` / `638` / `677` |
| `guard` | `_guard_ask`（反问额度，判+扣在锁里原子做） | `869` |
| `run_tool()` | `run_tool(..., gather_only=True)` | `1020` |
| `react()` | `agent_loop` | `1315` |
| `passthrough` | `_passthrough` | `1395` |
| `merge` | `_merge_observations` | `1266` |
| `render_actions` | `_render_action_block` | `1296` |

---

## 四、exit：十个值，不是八个

先纠正一句：常说"八个 exit"，**实际日志里会出现 10 个不同的值**——
因为有两个是**初值**，不经过任何 `break`。

`kind` 和 `exit` 是两回事：
- **`kind`**：**这一步**是什么性质（gather / action / stop / fallback / repeat / passthrough）
- **`exit`**：**整轮**是怎么结束的（写在最后一步上）

| # | `exit` | 谁设置 | 触发条件 | 正常吗 | 该做什么 |
|---|---|---|---|---|---|
| 1 | `single` | 初值 | `AGENT_LOOP=False`（循环关闭） | ✅ | 对照基线，不该出现多步 |
| 2 | `max_rounds` | 初值 | 循环跑满 `MAX_STEPS+MAX_ACTION_STEPS` 且没 break | ⚠️ | 说明某个 break 漏了；**该查** |
| 3 | `model_stop` | 循环 | 已有资料 + 模型选了 `LOOP_TOOLS` 之外的 | ✅ | 正常收手 |
| 4 | `passthrough` | `_passthrough` | **第 1 步**就选了自己会出答案的工具 | ✅ | §不变式：等同于旧行为 |
| 5 | `fallback` | 循环 | 本步路由没吐出合法 JSON（已有资料） | ⚠️ | 模型服从性下降；看 `router_raw` |
| 6 | `repeat` | 循环 | 工具 + 参数与前面某步**完全相同** | ✅ | 设计好的天花板，`log_event` 不是降级 |
| 7 | `max_steps` | 循环 | 取数步数用尽（默认 2） | ⚠️ | **`MAX_STEPS` 该不该提，就看这个数** |
| 8 | `max_action` | 循环 | 动作步数用尽（默认 2） | ⚠️ | 同上，看 `MAX_ACTION_STEPS` |
| 9 | `empty` | 循环 | 某一步一块没拿到 / 动作没返回结果 | ⚠️ | 检索空手、参数错；看 `app.log` |
| 10 | `budget` | 循环 | 累积资料 ≥ `RAG_CONTEXT_BUDGET` | ✅ | 预算设计好的上限；再查也放不下 |

### 为什么必须有它

> **没有 `exit`，"模型说够了"和"步数被掐断"在日志里长得一模一样。**

而这两件事的处理方式**完全相反**：

- `model_stop` 多 → 循环健康，**别动 `MAX_STEPS`**
- `max_steps` 多 → 路由想查第 3 次但被掐断，**该考虑提上限**
- `fallback` 多 → 模型服从性退化，该看提示词
- `max_rounds` 出现 → 代码 bug（有 break 没生效）

### 怎么用（真机上的例子）

```
G3 付费尺子：结构层 6/17 → 9/17，覆盖度 39.1% → 39.9%
真机多跳：第 3 步首次读到 exit=max_steps
```

第 3 步读到 `max_steps` 就是"它还想查，但被 LIMIT 掐了"的直接证据。
没有这个字段，只能说"感觉多跳好像没起作用"。

### 落盘位置

- `turns.jsonl` 的 `steps[-1]["exit"]`（端点不用改，`steps` 整条就在日志里）
- `done["exit"]`（给尺子读）

---

## 五、加一个工具的清单

1. 在 `TOOLS` 加一行（`desc` 写清**什么时候别用**、`args` 给**带参数的示例**）
2. 决定它属于 `GATHER` / `ACTION` / 终止 —— **判据是"执行完还能不能继续"**
3. 在 `run_tool` 加分支；如果是"进去一个参数出来一个结果"，放进 `PURE_TOOLS` 表即可
4. 如果它是终止类，确认 `gather_only=True` 时不需要短路（它本来就不取数）
5. 跑 `tests/test_agent_plumbing.py`（543 条）
6. 跑 `probes/_probe_route.py`，确认新工具没把老工具的路由带歪

★ 判据 4（路线图定的）：**一次只加一个工具**。
`list_topics` 那次就是加完之后探针抓到我把「有没有关于XX的资料」写进了它的触发词。

---

## 六、面试题

**Q：ReAct 和普通 RAG 的区别？**
> 普通 RAG 是"一次检索 → 一次生成"，模型没法判断资料够不够。
> ReAct 把"够不够"变成可观察的事实：查完再看，不够再查。代价是每多一步多一次路由调用。

**Q：为什么不用自由文本的 Thought/Action/Observation？**
> 小模型会**续写 Observation**——它见过太多这种格式，会自己编出工具返回值。
> 改成结构化 JSON 后：① 观察结果走 user 侧文本，不会被续写；② 每一步都能写成断言，
> 543 条尺子就是靠这个形状。

**Q：怎么保证不会死循环？**
> 三层：`for` 结构性上限、重复动作检测（工具+参数完全相同）、累积预算上限。
> 而且每个出口都记 `exit`，所以"正常收手"和"被掐断"在日志里分得开。

**Q：为什么只在最后生成一次？**
> 实测多跳多捞回 3 篇第二跳，覆盖度只从 39.1% 到 39.9%——多捞的资料没转化成答案。
> 循环的价值是**聚焦**（把多次检索合并去重后喂一次），不是"每步各答一段再缝起来"。

**Q：动作工具和取数工具为什么要分开计数？**
> 判据不是"取不取数"，是"执行完还能不能继续"。`calculate` 执行完还能继续查、继续算，
> 所以它不该被当成"模型说够了"。分成两本账之后，取数仍最多 2 步，动作单独 2 步。
