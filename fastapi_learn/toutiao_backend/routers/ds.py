import json
import httpx
from fastapi import APIRouter, Depends, Query, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from config.ds_conf import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from config.db_conf import get_db, AsyncSessionLocal
from models.user import User
from schemas import history
from utils.auth import get_current_user
from utils.response import success_response
from crud import ai as ai_crud
from agent.react import run_agent
import asyncio


router = APIRouter(prefix="/api/ai", tags=["ai"])

SYSTEM_PROMPT = ("你是新闻资讯助手，回答简洁、准确，用中文回答。"
                 "新闻分类（id:名称）：1:头条 2:社会 3:国内 4:国际 5:娱乐 6:体育 7:科技 8:财经"
                 "当用户按分类提问时，按上表理解他指的是哪一类。")
CONTEXT_TURNS = 10          # 喂给模型的历史轮数
AGENT_TIMEOUT = 120          # 整轮（含工具）最多等多久，秒
CHUNK_SIZE = 8               # 伪流式每块几个字

def build_messages(question: str, recent: list[dict]) -> list[dict]:
    """system + 历史 + 本次提问，拼成给模型的整段对话"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i in recent:
        messages.append({"role": "user", "content": i["message"]})
        messages.append({"role": "assistant", "content": i["response"]})
    messages.append({"role": "user", "content": question})
    return messages


@router.post("/chat")
async def ai_chat(
        payload: dict,
        db: AsyncSession = Depends(get_db),
        current_user: User = Depends(get_current_user)
):
    # ① 本轮提问：前端仍然发整个 messages，但只认最后一条
    raw_messages = payload.get("messages", [])
    if not raw_messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")
    question = raw_messages[-1]["content"]
    # ② 上下文由后端自己查，不信前端传的历史
    recent = await ai_crud.list_chats_for_model(db, current_user.id, CONTEXT_TURNS)

    # messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # for i in recent:
    #     messages.append({"role": "user", "content": i["message"]})
    #     messages.append({"role": "assistant", "content": i["response"]})
    # messages.append({"role": "user", "content": question})
    messages = build_messages(question, recent)

    # ① 先把 ReAct 循环跑完（阻塞，工具轮全部处理掉）
    try:
        result = await asyncio.wait_for(run_agent(messages, db), timeout=AGENT_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="AI 响应超时，请稍后重试")
    except RuntimeError as e:  # call_model 里抛的模型接口错误
        raise HTTPException(status_code=502, detail=f"模型调用失败: {e}")

    answer = result["answer"] or "抱歉，我没能生成回答。"
    trace = result["trace"]

    # ② 先落库，再吐流。这样前端中途关页面也不丢记录
    try:
        async with AsyncSessionLocal() as session:
            await ai_crud.save_chat(session, current_user.id, question, answer)
    except Exception as e:
        print(f"[chat] 落库失败（不影响回答）: {type(e).__name__}: {e}")

    # ③ 把已经完整的答案切成小块，伪装成 SSE
    async def fake_stream():
    # 先报每条工具调用（前端不解析也不会出错）
        for t in trace:
            evt = {"type": "tool", "name": t["tool"], "args": t["args"]}
            yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

        for i in range(0, len(answer), CHUNK_SIZE):
            chunk = answer[i:i+CHUNK_SIZE]
            payload_chunk = {"choices": [{"delta": {"content": chunk}}]}
            yield f"data: {json.dumps(payload_chunk, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"


    return StreamingResponse(
        fake_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

@router.post("/agent")
async def ai_agent(
        payload: dict,
        db: AsyncSession = Depends(get_db),
        current_user: User = Depends(get_current_user)
):
    """调试用：非流式，返回完整 trace，前端不走这个"""
    raw_messages = payload.get("messages", [])
    if not raw_messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")
    question = raw_messages[-1]["content"]

    recent = await ai_crud.list_chats_for_model(db, current_user.id, CONTEXT_TURNS)
    messages = build_messages(question, recent)

    result = await run_agent(messages, db)

    async with AsyncSessionLocal() as session:
        await ai_crud.save_chat(session, current_user.id, question, result["answer"])

    return success_response(
        message="成功",
        data=result
    )




@router.get("/history")
async def get_history(
        page: int = Query(1, ge=1, alias="page"),
        page_size: int = Query(10, ge=1, le=50, alias="pageSize"),
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    total, rows = await ai_crud.list_chats(db, user.id, page, page_size)
    items = [{
        "id": row.id,
        "question": row.message,
        "answer": row.response,
        "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S")
    } for row in rows]
    return success_response(
        message="获取成功",
        data={
            "total": total,
            "list": items,
            "hasMore": total > page * page_size
        }
    )









