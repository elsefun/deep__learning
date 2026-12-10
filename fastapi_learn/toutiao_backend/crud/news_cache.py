from fastapi.encoders import jsonable_encoder
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from models.news import Category, News
from sqlalchemy import func
from cache import news_cache
from fastapi.encoders import jsonable_encoder
from schemas.base import NewsItemBase


# 增删改查

# 获取分类
async def get_categories(db: AsyncSession, skip: int = 0, limit: int = 100):
    # 先尝试查询缓存
    result_cache = await news_cache.get_categories_cache()
    if result_cache:
        return result_cache

    result = await db.execute(
        select(Category).order_by(Category.sort_order).offset(skip).limit(limit)
    )
    result = result.scalars().all()
    result2json = [jsonable_encoder(item) for item in result]
    # 写入缓存
    if result2json:
        await news_cache.set_categories_cache(data=result2json, expire=7200)
    # 返回数据
    return result2json



# 获取新闻列表
async def get_news_list(db: AsyncSession, category_id: int = 0, skip: int = 0, limit: int = 10):
    # 查询指定分类下的所有新闻
    # 跳过的数量 skip = (当前页码 - 1) * 每页数量
    # 先尝试查询缓存
    page = skip // limit + 1
    result_cache = await news_cache.get_news_list_cache(category_id=category_id, page=page, page_size=limit)
    if result_cache:
        return result_cache
    # 缓存里查不到，去数据库查
    result = await db.execute(select(News).where(News.category_id == category_id).offset(skip).limit(limit))
    result = result.scalars().all()
    # 写入缓存
    result2pydantic2dict = [
        NewsItemBase.model_validate(item).model_dump(mode="json", by_alias=True)
        for item in result
    ]
    if result2pydantic2dict:
        await news_cache.set_news_list_cache(
            category_id=category_id, page=page, page_size=limit,
            data=result2pydantic2dict, expire=7200
        )
    return result2pydantic2dict


# 获取总量
async def get_news_count(db: AsyncSession, category_id: int):
    result = await db.execute(select(func.count(News.id)).where(News.category_id == category_id))
    return result.scalar_one()

# 获取新闻详情
"""
"id": news_id,
"title": "新闻标题",
"content": "新闻内容",
"image": "null",
"author": "新闻作者",
"publishTime": "2023-04-01 12:00",
"category": "新闻分类",
"views": 1,
"relatedNews":[]
"""
async def get_news_detail(db: AsyncSession, news_id: int):
    # 一条 join 查询，把新闻和它的分类名一起取出来（不要一条字段查一次库）
    stmt = (
        select(News, Category.name)
        .join(Category, News.category_id == Category.id)  # 显式指定连接条件
        .where(News.id == news_id)
    )
    result = await db.execute(stmt)
    row = result.first()   # 返回 (News对象, 分类名)，查不到就是 None
    if row is None:
        return None        # 交给路由层返回 404

    item, category_name = row
    return {
        "id": item.id,
        "title": item.title,
        "content": item.content,
        "image": item.image,
        "author": item.author,
        # 前端详情页用的是驼峰 publishTime，这里和前端对齐
        "publishTime": item.publish_time.strftime("%Y-%m-%d %H:%M") if item.publish_time else "",
        "category": category_name,
        "categoryId": item.category_id,
        "views": item.views,
        "relatedNews": []
    }

# 浏览次数+1
async def update_news_views(db: AsyncSession, news_id: int):
    result = await db.execute(update(News).where(News.id == news_id).values(views=News.views + 1))
    await db.commit()

    # 更新 -- 检查数据库是否真的命中了数据
    return result.rowcount > 0

# 获取同类推荐新闻
async def get_related_news(db: AsyncSession, news_id: int, category_id: int, limit: int = 5):
    result = await db.execute(
        select(News).where(News.id != news_id, News.category_id == category_id).order_by(News.views.desc()).limit(limit)
    )
    related_news =  result.scalars().all()
    return [{
        "id": item.id,
        "title": item.title,
        "content": item.content,
        "image": item.image,
        "author": item.author,
        # 前端详情页用的是驼峰 publishTime，这里和前端对齐
        "publishTime": item.publish_time.strftime("%Y-%m-%d %H:%M") if item.publish_time else "",
        # "category": category_name,
        "categoryId": item.category_id,
        "views": item.views,
    } for item in related_news]

"""
select
case when movie_rating >= 9 then '神作'
     when movie_rating >= 8 then '优秀'
     when movie_rating >= 7 then '良好'
     else '一般'
     end as grade

"""


















