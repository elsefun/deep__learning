from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from models.user import User, UserToken
from sqlalchemy import func
from schemas.user import UserRequest, UserUpdateRequest
from utils.security import get_password_hash, verify_password
import uuid
from datetime import datetime, timedelta
from fastapi import HTTPException
from models.favorite import Favorite
from models.news import News




# 检查当前用户是否收藏了当前新闻
async def is_news_favorite(
        db: AsyncSession,
        user_id: int,
        news_id: int
):
    result = await db.execute(select(Favorite).where(Favorite.user_id == user_id, Favorite.news_id == news_id))
    return result.scalar_one_or_none() is not None


# 添加当前用户对当前新闻的收藏
async def add_news_favorite(
        db: AsyncSession,
        user_id: int,
        news_id: int
):
    db_obj = Favorite(user_id=user_id, news_id=news_id)
    db.add(db_obj)
    await db.commit()
    await db.refresh(db_obj)
    return db_obj

# 取消当前用户对当前新闻的收藏
async def remove_news_favorite(
        db: AsyncSession,
        user_id: int,
        news_id: int
):
    result = await db.execute(delete(Favorite).where(Favorite.user_id == user_id, Favorite.news_id == news_id))
    await db.commit()
    # 检查命中
    return result.rowcount > 0

# 获取当前用户收藏的新闻列表
async def get_news_favorite_list(
        db: AsyncSession,
        user_id: int,
        page: int = 1,
        page_size: int = 10
):
    # 总量 + 收藏的新闻列表
    total = await db.execute(select(func.count()).where(Favorite.user_id == user_id))
    total = total.scalar_one()
    # 获取收藏列表，联表查询join + 收藏时间排序 + 分页
    # select(查询主题模型类).join(联合查询的模型类 ，联合查询的条件).where().order_by().offset().limit()
    query = (select(News, Favorite.created_at.label("favorite_time"),Favorite.id.label("favorite_id")).
             join(Favorite, Favorite.news_id == News.id).where(Favorite.user_id == user_id).
             order_by(Favorite.created_at.desc()).offset((page - 1) * page_size).limit(page_size))
    result = await db.execute(query)
    rows = result.all()
    return total, rows

# 清空当前用户收藏的新闻列表
async def clear_news_favorite(
        db: AsyncSession,
        user_id: int
):
    result = await db.execute(delete(Favorite).where(Favorite.user_id == user_id))
    await db.commit()
    return result.rowcount or 0



