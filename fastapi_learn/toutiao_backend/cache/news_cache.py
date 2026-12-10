from config import cache_conf
from typing import Dict, List, Any, Optional


# 新闻相关的缓存方法：新闻分类的读取和写入
# key - value1
CATEGORIES_KEY = "news:categories"
NEWS_LIST_PREFIX = "news:list:"


# 获取新闻分类缓存
async def get_categories_cache():
    return await cache_conf.get_json_cache(CATEGORIES_KEY)

# 写入新闻分类缓存
async def set_categories_cache(data: list[Dict[str, Any]], expire: int = 7200):
    return await cache_conf.set_cache(CATEGORIES_KEY, data, expire)

# 获取新闻列表缓存
async def get_news_list_cache(category_id: Optional[int], page: int, page_size: int):
    category_path = category_id if category_id is not None else "all"
    return await cache_conf.get_json_cache(f"{NEWS_LIST_PREFIX}{category_path}:{page}:{page_size}")


# 写入新闻列表缓存 : key = news_list:分类id:页码:每页数量 + 列表数据 + 过期时间
async def set_news_list_cache(
        category_id: Optional[int],    # 分类id
        page: int,           # 页码
        page_size: int,      # 每页数量
        data: list[Dict[str, Any]],
        expire: int = 1800
):
    category_path = category_id if category_id is not None else "all"
    key = f"{NEWS_LIST_PREFIX}{category_path}:{page}:{page_size}"
    return await cache_conf.set_cache(key, data, expire)




