# agent/react.py
# ReAct 主循环：思考(调模型) -> 行动(执行工具) -> 观察(结果回传) -> 再思考
import json

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from agent.tools import TOOL_IMPL, TOOLS
from config.ds_conf import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

MAX_ROUNDS = 10          # 最多几轮"模型-工具"往返，防止死循环烧额度


async def call_model(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """
    请求一次 DeepSeek，返回 choices[0].message（一个 dict）。

    要点：
    - stream=False，骨架阶段不走流式
    - tools 放在 body 顶层，和 messages 同级
    - thinking 关掉，否则 content 为空、全烧在思考上
    """
    # TODO 你来写
    """一次请求 = 一次思考。返回 message 对象：可能是一句答案，也可能是一条调工具指令。"""
    # 构建请求体
    body = {
        "model": DEEPSEEK_MODEL,   # 请求的模型对象
        "messages": messages,   # 消息列表
        "stream": False,   # 是否流式返回
        "thinking": {"type": "disabled"},   # 是否开启思考模式
    }
    # 有工具才把工具一并加入请求体
    if tools:
        body["tools"] = tools
    # 开启一次连接会话
    async with httpx.AsyncClient(timeout=60) as client:
        # 发送POST请求调大模型接口
        resp = await client.post(
            f"{DEEPSEEK_BASE_URL}/chat/completions",    # 接口地址
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},    # 请求头
            json=body,   # 请求体，内容
        )
    # 如果请求失败，抛出异常
    if resp.status_code != 200:
        raise RuntimeError(f"Deepseek {resp.status_code}: {resp.text[:300]}")
    # 请求成功，返回结果
    return resp.json()["choices"][0]["message"]


async def run_agent(
        messages: list[dict],
        db: AsyncSession,
        max_rounds: int = MAX_ROUNDS,
) -> dict:
    """
    ReAct 循环。返回 {"answer": str, "trace": [...], "rounds": int}

    trace 每项形如 {"tool": name, "args": {...}, "result": "JSON 字符串"}，
    方便你观察它到底调了什么。
    """
    # TODO 你来写：循环里判断 tool_calls -> 执行 -> 追加消息 -> 再请求
    """主循环：拿到 tool_calls 就执行，执行完继续问，直到模型不再调工具。"""
    trace = []
    # 遍历最大次数，react骨架循环
    for round_no in range(1, max_rounds + 1):
        # 调用模型，获取回复
        msg = await call_model(messages, tools=TOOLS)
        # 提取 tool_calls
        tool_calls = msg.get("tool_calls")

        # 没有 tool_calls，证明react循环终止，返回模型最终的回答 + 记录的信息 + 跑了几步
        if not tool_calls:
            return {
                "answer": msg.get("content") or "",
                "trace": trace,
                "rounds": round_no,
            }

        # 模型选择了工具，提示词里面得先加入 tool_calls + 模型的回答，因为后面继续循环模型要看到本轮的选择
        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": tool_calls,
        })

        # 执行工具，模型可能选择了不止一种工具，所以需要遍历 tool_calls
        for call in tool_calls:
            # 提取工具调用的名称和参数，参数是 JSON 字符串
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"] or "{}"
            # 尝试解析参数，把 JSON 字符串转成字典
            try:
                args = json.loads(raw_args)
            # 兜底
            except json.JSONDecodeError:
                args = {}
            # 按名字取实现函数
            impl = TOOL_IMPL.get(name)
            # 如果没有实现函数，返回错误给模型，会自己改
            if impl is None:
                result = {"error": f"未知的工具: {name}"}
            # 如果有实现函数，调用它
            else:
                try:
                    # 真正执行，db 第一位，其余按名展开
                    result = await impl(db, **args)
                except Exception as e:
                    # 捕获异常，返回错误给模型
                    result = {"error": f"{type(e).__name__}: {e}"}
            # 将结果转成 JSON 字符串， 中文不转义
            content = json.dumps(result, ensure_ascii=False)
            # 提示词里要加入这次工具调用的结果，给模型参考
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": content,
            })
            # 记录下来本次的，工具 + 工具需要的参数 + 工具调用的结果
            trace.append({
                "tool": name,
                "args": args,
                "result": content,
            })

    return {
        "answer": "（已达到最大轮数，未能得出结论）",
        "trace": trace,
        "rounds": max_rounds,
    }




"""
with t1 as (
select  cast(release_year as unsigned) as ys,
        count(*) as cnt,
        round(avg(movie_rating), 2) as avg_rating
        from movies
        where release_year regexp '^[0-9]{4}$'
        group by ys
        order by ys
),
t2 as (
select ys, title
from ( select cast(release_year as unsigned) as ys,
        title,
        row_number() over (partition by release_year order by movie_rating desc, comment_count desc) as rn
        from movies
        where release_year regexp '^[0-9]{4}$' ) t
    where rn = 1
)
select  t1.ys,
        t1.cnt,
        t1.avg_rating,
        t2.title,
        sum(t1.cnt) over (order by t1.ys) as cum_cnt,
        round(sum(t1.cnt) over (order by t1.ys) * 100.0 / sum(t1.cnt) over (), 2) as cum_pct
    from t1
    join t2 on t1.ys = t2.ys
    where t1.cnt >= 3
    order by t1.ys
    limit 15;
"""





























