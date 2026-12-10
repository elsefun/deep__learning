from openpyxl.worksheet import page
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete, insert
from models.user import User, UserToken
from sqlalchemy import func
from utils.security import get_password_hash, verify_password
from datetime import datetime, timedelta
from fastapi import HTTPException
from models.news import News
from models.history import History


# 添加浏览记录
async def add_history(db: AsyncSession, user_id: int, news_id: int):
    # 检查当前新闻是否浏览过
    row = (await db.execute(
        select(History).where(History.user_id == user_id, History.news_id == news_id)
    )).scalar_one_or_none()

    if row:
        row.view_time = datetime.now()
        await db.commit()
        return row

    db_history = History(user_id=user_id, news_id=news_id)
    db.add(db_history)
    await db.commit()
    await db.refresh(db_history)  # ← refresh 传的是有引用的对象
    return db_history

# 获取历史列表
async def get_history_list(
    db  : AsyncSession,
    user_id: int,
    page: int = 1,
    page_size: int = 10
):
    total = (await db.execute(
        select(func.count()).select_from(History).where(History.user_id == user_id)
    )).scalar_one()

    rows = (await db.execute(
        select(News, History.view_time.label("view_time"), History.id.label("history_id"))
        .join(History, History.news_id == News.id)
        .where(History.user_id == user_id)
        .order_by(History.view_time.desc())
        .offset((page - 1) * page_size).limit(page_size)
    )).all()
    return total, rows

# 删除单条浏览记录
async def delete_history(db: AsyncSession, user_id: int, news_id: int):
    result = await db.execute(
        delete(History).where(History.user_id == user_id, History.news_id == news_id)
    )
    await db.commit()
    return result.rowcount > 0

# 删除全部浏览记录

async def clear_history(db: AsyncSession, user_id: int):
    result = await db.execute(
        delete(History).where(History.user_id == user_id)
    )
    await db.commit()
    return result.rowcount > 0

