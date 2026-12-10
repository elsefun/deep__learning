# agent/tools.py
# 这里放两张表：给模型看的说明书(TOOLS)，和自己用的实现表(TOOL_IMPL)
# 两个表里的 name 必须完全一致
from crud import news_cache
from sqlalchemy.ext.asyncio import AsyncSession
from crud import news as news_crud

# ── 单次最多给模型几条新闻：怕 token 炸 ──
MAX_NEWS_LIMIT = 10
# ── 每条描述最多留多少字：description 是 varchar(500)，全吐出去太占预算 ──
MAX_DESC_CHARS = 120
# ── 正文最多留多少字：content 是 text 类型，一条几千字，整段塞进去会吃掉整轮预算 ──
MAX_CONTENT_CHARS = 600

# todo：第一个工具，列出所有新闻分类
async def list_categories(db: AsyncSession):
    # 从数据库里获取所有新闻分类
    # 命中缓存返回 dict 列表，未命中回源后返回 ORM 列表
    cats = await news_cache.get_categories(db=db)
    # 统一整理成纯 dict 列表
    out = []
    for cat in cats:
        # 缓存命中：本来就是 dict
        if isinstance(cat, dict):
            out.append(
                {"name": cat["name"], "id": cat["id"]}
            )
        # 回源：是 ORM 对象
        else:
            out.append(
                {"name": cat.name, "id": cat.id}
            )
    return out

# todo：第二个工具，按照分类id取出新闻，默认取前5条新闻，且只取出id，title，description， author
async def get_news_desc(db: AsyncSession, category_id: int, limit: int = 5):
    # 从数据库里获取新闻
    if not category_id:
        return {"error": "category_id 必填，先用 list_categories 拿到分类 id 再查"}

    # ② 钳制条数：模型可能传 100，一条描述就 500 字，很容易把上下文撑爆
    limit = max(1, min(int(limit), MAX_NEWS_LIMIT))


    news = await news_crud.get_news_list(db=db, category_id=category_id, limit=limit)
    # 统一整理成纯 dict 列表
    return {
        "count": len(news),
        "items": [
            {
                "id": item.id,
                "title": item.title,
                # description 允许 NULL，None 会变 JSON 的 null，模型容易当成「没内容」
                "description": (item.description or "")[:MAX_DESC_CHARS],
                "author": item.author or "",
            }
            for item in news
        ],
    }

# todo：第三个工具，按照新闻id取出新闻详情
async def get_news_detail(db: AsyncSession, news_id: int):
    if not news_id:
        return {"error": "news_id 必填，先用 get_news_desc 拿到新闻 id 再查"}
    # 从数据库里取出新闻详情
    news = await news_crud.get_news_detail(db=db, news_id=news_id)

    if news is None:
        return {"error": f"没有 id={news_id} 这条新闻，id 必须来自 get_news_desc 的返回"}
    content = news["content"] or ""

    # ③ 只挑模型用得上的字段
    #    crud 那边还带了 image / views / relatedNews，对回答没帮助，白占 token
    return {
        "id": news["id"],
        "title": news["title"],
        "author": news["author"] or "",
        "publish_time": news["publishTime"],  # 注意 key 是驼峰，crud 里就写成了这样
        "category": news["category"],
        "content": content[:MAX_CONTENT_CHARS],
        # ④ 明确告诉模型「这不是全文」，否则它会以为新闻就这么短
        "content_truncated": len(content) > MAX_CONTENT_CHARS,
    }

# todo：第四个工具，按关键字搜新闻，默认查询发布时间前5条新闻，且只取出id，title，description，author
async def search_news_by_keyword(
        db: AsyncSession,
        keyword: str,
        category_id: int = 0,
        limit: int = 5
):
    # ① 去掉首尾空格：模型偶尔会传 " 科技 "
    keyword = (keyword or "").strip()
    if not keyword:
        return {"error": "keyword 不能为空，请向用户确认要搜索什么内容"}
    # ② 钳制条数，和 get_news_desc 保持同一套上限
    limit = max(1, min(int(limit), MAX_NEWS_LIMIT))
    result = await news_crud.search_news(
        db=db,
        keyword=keyword,
        category_id=category_id or 0,
        limit=limit
    )
    if not result:
        return {"error": f"没有找到与 {keyword} 相关的新闻"}
    return {
        "count": len(result),
        "items": [
            {
                "id": item.id,
                "title": item.title,
                "description": (item.description or ""),
                "author": item.author or "",
            }
            for item in result
        ],
    }



# ===================================================================================================
TOOLS: list[dict] = [
    # TODO 先加第一个无参数工具，用来验证循环能不能跑通
    {
        "type": "function",
        "function": {
            "name": "list_categories",
            "description": "列出全部新闻分类及其 id。当用户问有哪些分类、或需要按分类查新闻时调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    # TODO 第二个工具，按分类id取新闻基础信息
    {
        "type": "function",
        "function": {
            "name": "get_news_desc",
            "description":  "按分类 id 取该分类下的新闻基础信息（id/title/description/author）。"
                            "调用前必须先调用 list_categories 拿到分类 id；"
                            "用户没说是哪个分类时，先查分类或先问，不要自己编 id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category_id": {"type": "integer",
                                    "description": "新闻分类 id，必须是 list_categories 返回过的值"},
                    "limit": {"type": "integer",
                              "description": "最多返回多少条新闻，1~10 ,默认 5 条"},
                },
            },
            "required": ["category_id"],
        },
    },
    # TODO 第三个工具，按新闻id取新闻详情
    {
        "type": "function",
        "function": {
            "name": "get_news_detail",
            "description": "按新闻 id 取一条新闻的详情（标题、作者、发布时间、分类、正文节选）。"
                            "调用前必须先调用 get_news_desc 拿到新闻 id；"
                            "用户问「这条新闻讲了什么」「详细内容」时用本工具。"
                            "注意：返回的正文是节选，不是全文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "news_id": {"type": "integer",
                                "description": "新闻 id，必须是 get_news_desc 返回过的值"},
                },
            },
            "required": ["news_id"],
        },
    },
    # TODO 第四个工具，按关键字搜新闻
    {
        "type": "function",
        "function": {
            "name": "search_news_by_keyword",
            "description": "按关键字搜新闻（id/title/description/author）。"
                            "调用前必须先调用 list_categories 拿到分类 id；"
                            "用户没说是哪个分类时，先查分类或先问，不要自己编 id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string",
                                "description": "要搜索的关键词，只匹配新闻标题"},
                    "category_id": {"type": "integer",
                                    "description": "可选。只在用户明确说了要看哪个分类时才传；不传或传 0 表示全部分类"},
                    "limit": {"type": "integer",
                              "description": "最多返回多少条新闻，1~10,默认 5 条"},
                },
            },
            "required": ["keyword"],
        },
    },
]

TOOL_IMPL: dict = {
    # name -> async 函数，签名统一成 async def xxx(db, **kwargs)
    "list_categories": list_categories,
    "get_news_desc": get_news_desc,
    "get_news_detail": get_news_detail,
    "search_news_by_keyword": search_news_by_keyword,
}





