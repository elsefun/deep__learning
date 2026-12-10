from fastapi import HTTPException
from fastapi import APIRouter, Query
from sqlalchemy.ext.asyncio import AsyncSession
from config.db_conf import get_db
from fastapi import Depends
from models.user import User
from utils.auth import get_current_user
from utils.response import success_response
from crud import favorite
from schemas.favorite import FavoriteCheckRequest, FavoriteAddRequest, FavoriteListResponse
from starlette import status

router = APIRouter(prefix="/api/favorite", tags=["favorite"])

@router.get("/check")
async def check_favorite(
        db: AsyncSession = Depends(get_db),
        news_id: int = Query(..., alias="newsId"),
        user: User = Depends(get_current_user),
):
    result = await favorite.is_news_favorite(db, user.id, news_id)
    return success_response(message="查询收藏状态成功", data=FavoriteCheckRequest(is_favorite=result))

@router.post("/add")
async def add_favorite(
        data: FavoriteAddRequest,
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    await favorite.add_news_favorite(db, user.id, data.news_id)
    return success_response(message="收藏成功", data=None)

# 取消收藏
@router.delete("/remove")
async def remove_favorite(
        news_id: int = Query(..., alias="newsId"),
        db: AsyncSession = Depends(get_db),
        user_r: User = Depends(get_current_user),
):
    result = await favorite.remove_news_favorite(db, user_r.id, news_id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="取消收藏失败")
    return success_response(message="取消收藏成功")

# 获取收藏列表,并且分页
@router.get("/list")
async def get_favorite_list(
        page: int = Query(1, alias="page"),
        page_size: int = Query(10, ge=1, le=100, alias="pageSize"),
        db: AsyncSession = Depends(get_db),
        user_need: User = Depends(get_current_user),
):
    total, rows = await favorite.get_news_favorite_list(db, user_need.id, page, page_size)
    favorite_list = [{
        **news.__dict__,
        "favorite_time": favorite_time,
        "favorite_id": favorite_id
    } for news,favorite_time,favorite_id in rows]
    has_more = total > page * page_size
    return success_response(message="获取收藏列表成功", data=FavoriteListResponse(list=favorite_list, total=total, hasMore=has_more))

# 清空收藏列表
@router.delete("/clear")
async def clear_favorite(
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    result = await favorite.clear_news_favorite(db, user.id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="清空收藏列表失败")
    return success_response(message="清空收藏列表成功,一共" + str(result) + "条")

