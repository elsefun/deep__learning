from fastapi import HTTPException
from fastapi import APIRouter, Query
from sqlalchemy.ext.asyncio import AsyncSession
from config.db_conf import get_db
from fastapi import Depends
from models.user import User
from utils.auth import get_current_user
from utils.response import success_response
from crud import history
from starlette import status
from models.history import History
from schemas.history import HistoryAddRequest, HistoryListResponse, HistoryNewsItemResponse

router = APIRouter(prefix="/api/history", tags=["history"])

# 添加浏览记录
@router.post("/add")
async def add_history(
        data: HistoryAddRequest,
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    result = await history.add_history(db, user.id, data.news_id)
    return success_response(message="添加浏览记录成功", data=result)

# 获取历史列表
@router.get("/list")
async def get_history_list(
        page: int = Query(1, title="页码"),
        page_size: int = Query(10, title="每页数量"),
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    total, rows = await history.get_history_list(db, user.id, page, page_size)
    items = [
        HistoryNewsItemResponse(**{**news.__dict__, "history_id": hid, "view_time": vt})
        for news, vt, hid in rows
    ]
    return success_response(
        message="获取历史列表成功",
        data=HistoryListResponse(list=items, total=total, hasMore=total > page * page_size),
    )

# 删除单条浏览记录
@router.delete("/delete/{news_id}")
async def delete_history(
        news_id: int,
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    result = await history.delete_history(db, user.id, news_id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="浏览记录不存在")
    return success_response(message="删除浏览记录成功")

# 删除全部浏览记录
@router.delete("/clear")
async def clear_history(
        db: AsyncSession = Depends(get_db),
        user: User = Depends(get_current_user),
):
    result = await history.clear_history(db, user.id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="浏览记录不存在")
    return success_response(message="删除全部浏览记录成功")


