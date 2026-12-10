from fastapi.encoders import jsonable_encoder
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from models.news import Category, News
from sqlalchemy import func
from cache import ai_cache
from fastapi.encoders import jsonable_encoder
from schemas.base import NewsItemBase
from models.ai_chat import AIChat


# 保存聊天记录
async def save_chat(
        db: AsyncSession,
        user_id: int,
        message: str,
        response: str,
        limit: int = 10,
):
    history = AIChat(user_id=user_id, message=message, response=response)
    db.add(history)
    await db.commit()
    await db.refresh(history)
    # 取出最新的 limit 条
    rows = (await db.execute(
        select(AIChat).where(AIChat.user_id == user_id)
        .order_by(AIChat.created_at.desc())
        .limit(limit)
    )).scalars().all()
    data = [{"message": r.message, "response": r.response}
            for r in reversed(rows)]
    # 写入缓存
    if data:
        await ai_cache.save_context_cache(user_id, data)
    return history

# ① 给前端：分页展示，新 → 旧
async def list_chats(db, user_id, page=1, page_size=10):
    # 查询总条数,通过判断当前用户id和数据库里的用户id来获取
    total = (await db.execute(select(func.count()).where(AIChat.user_id == user_id))).scalar_one_or_none()
    # 查询分页数据
    rows = (await db.execute(
        select(AIChat).where(AIChat.user_id == user_id)
        .order_by(AIChat.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )).scalars().all()
    return total, rows



# ② 给模型：最近 limit 轮，内部调用，不对外暴露
async def list_chats_for_model(db, user_id, limit=10):
    # 优先从缓存获取
    rows = await ai_cache.get_context_cache(user_id)
    if rows:
        return rows

    # 查询数据库
    rows = (await db.execute(
        select(AIChat).where(AIChat.user_id == user_id)
        .order_by(AIChat.created_at.desc())
        .limit(limit)
    )).scalars().all()
    data = [{"message": r.message, "response": r.response}
            for r in reversed(rows)]
    return data



