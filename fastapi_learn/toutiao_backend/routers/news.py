from fastapi import APIRouter, Depends, Query, HTTPException
from crud import news
from config.db_conf import get_db
from sqlalchemy.ext.asyncio import AsyncSession
from utils.response import success_response
from crud import news_cache

# 创建 APIRouter 实例
# 前缀为 /api/news，标签为 news
router = APIRouter(prefix="/api/news", tags=["news"])

# 接口实现流程
# 1. 模块化路由 -> API 接口规范文档
# 2. 定义模型类 -> 数据库表 （数据库设计文档）
# 3. 在crud文件夹里创建文件，封装操作数据库的方法
# 4. 在路由处理函数里面调用 crud 文件里面的方法，响应结果


@router.get("/categories")
# 获取新闻分类,skip 跳过, limit 限制
async def get_categories(skip: int = 0, limit: int = 100, db: AsyncSession = Depends(get_db)):
    # 先获取数据库中的新闻分类数据 -> 先定义模型类 -> 在定义方法
    # 调用 crud 文件里面的方法，获取新闻分类数据
    categories = await news_cache.get_categories(db, skip, limit)
    return {
        "code": 200,
        "message": "获取新闻分类成功",
        "data": categories
    }

@router.get("/list")
async def get_news_list(
        category_id: int = Query(..., alias="categoryId"),
        page: int = 1,
        page_size: int = Query(10, alias="pageSize", le=100),
        db: AsyncSession = Depends(get_db)
):
    # 思路： 处理分页规则 -- 查询新闻列表 -- 计算总量 -- 计算是否还有更多
    offset = (page - 1) * page_size
    news_list = await news_cache.get_news_list(db, category_id, offset, page_size)
    total = await news.get_news_count(db, category_id)
    has_more = total > offset + page_size

    return {
        "code": 200,
        "message": "获取新闻列表成功",
        "data":{
            "list": news_list,
            "total": total,
            "hasMore": has_more
        }
    }


@router.get("/detail")
async def get_news_detail(
        news_id: int = Query(..., alias="id"),
        db: AsyncSession = Depends(get_db)
):
    # crud 里已经组装好直接就绪的 dict，路由原样透传即可
    news_detail = await news.get_news_detail(db, news_id)
    # 查不到就返回 404，不要让 None 往上冒
    if news_detail is None:
        raise HTTPException(status_code=404, detail="新闻不存在")

    # 浏览次数+1
    views_updated = await news.update_news_views(db, news_id)
    if not views_updated:
        raise HTTPException(status_code=500, detail="更新浏览次数失败")

    # 获取同类推荐新闻
    related_news = await news.get_related_news(db, news_id, news_detail["categoryId"], 5)
    news_detail["relatedNews"] = related_news

    return {
        "code": 200,
        "message": "获取新闻详情成功",
        "data": news_detail
    }

