from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from models.news import Category, News
from sqlalchemy import func


# 增删改查

# 获取分类
async def get_categories(db: AsyncSession, skip: int = 0, limit: int = 100):
    result = await db.execute(
        select(Category).order_by(Category.sort_order).offset(skip).limit(limit)
    )
    return result.scalars().all()


# 获取新闻列表
async def get_news_list(db: AsyncSession, category_id: int = 0, skip: int = 0, limit: int = 10):
    # 查询指定分类下的所有新闻
    result = await db.execute(select(News).where(News.category_id == category_id).offset(skip).limit(limit))
    return result.scalars().all()

# 获取总量
async def get_news_count(db: AsyncSession, category_id: int):
    result = await db.execute(select(func.count(News.id)).where(News.category_id == category_id))
    return result.scalar_one()

# ── 搜索的硬上限：怕 token 吃不消，一次最多就返回这么多 ──
# 外面传再大的 limit 也只按这个值算，想调上限只改这一行
MAX_LIMIT = 5


# 关键词搜索新闻（标题包含关键词，可选按分类过滤）
async def search_news(db: AsyncSession, keyword: str = "", category_id: int = 0,
                      skip: int = 0, limit: int = 5):
    # ── 第一步：把 limit 钳进 [1, MAX_LIMIT] ──
    # 传 100 也只给 5 条；传 0 或负数当 1 条
    # （SQL 里 limit(0) 的意思是「一条都不要」，很容易被误传成「要默认值」，所以要兜一下）
    limit = max(1, min(limit, MAX_LIMIT))

    # ── 第二步：不许翻页 ──
    # skip>0 就等于要拿第二批 5 条，总量立刻就破了上限，所以直接返回空。
    # 返回空而不是「偷偷把 skip 当 0 用」：调用方才知道这里不支持翻页，
    # 不会把第 1 页的数据当成第 N 页继续用
    if skip != 0:
        return []

    stmt = select(News)
    # 有关键词才加 like 条件；空字符串 = 不过滤，返回全部
    # 只匹配 title、不匹配 description：描述里随便提一句关键词就算命中，
    # 结果会非常杂（搜「科技」能搜出「工程师奖表彰大会」），对使用者没意义
    if keyword:
        stmt = stmt.where(News.title.like(f"%{keyword}%"))
    # category_id 传 0 表示不限分类
    if category_id:
        stmt = stmt.where(News.category_id == category_id)
    # 最新的排前面
    stmt = stmt.order_by(News.publish_time.desc()).offset(skip).limit(limit)

    result = await db.execute(stmt)
    return result.scalars().all()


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

