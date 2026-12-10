import json
from config import cache_conf

# HISTORY_PREFIX = "ai:history:"     # ai:history:{uid}:{page}:{page_size}
CONTEXT_PREFIX = "ai:context:"     # ai:context:{uid}  -> list

HISTORY_TTL = 600                  # 10 分钟，列表变化快，别设太长
CONTEXT_TTL = 86400                # 1 天
CONTEXT_MAX = 10                   # 只保留最近 10 轮



# ============ 上下文（喂模型用）============
async def save_context_cache(user_id, items: list[dict], limit=10):
    """保存用户上下文"""
    key = f"{CONTEXT_PREFIX}{user_id}"
    # 再保存新的十条，永远只保留十条数据
    return await cache_conf.set_cache(
        key, items[-limit:], 86400
    )

async def get_context_cache(user_id):
    raw = await cache_conf.get_json_cache(f"{CONTEXT_PREFIX}{user_id}")
    return raw




