import json

import redis.asyncio as redis
from typing import Any



# wsl -d Ubuntu-22.04 -u root -- bash -lc "cd /home/elsefun/redis-8.10.1 && redis-server redis.conf --daemonize yes"
# wsl -d Ubuntu-22.04 -u root -- redis-cli
# wsl -d Ubuntu-22.04 -u root -- redis-cli --scan --pattern "news:*"
# wsl -d Ubuntu-22.04 -u root -- bash -lc "redis-cli GET news:categories | python3 -m json.tool"

REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_DB = 0


# 创建redis的链接对象
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    db=REDIS_DB,
    decode_responses=True,
    socket_connect_timeout=1,   # 连不上最多等 1 秒
    socket_timeout=1,           # 命令执行最多等 1 秒
)
# 设置 和 读取（字符串 和 列表或字典）“[{}]"
# 读取：字符串
async def get_cache(key: str):
    try:
        return await redis_client.get(key)
    except Exception as e:
        print(f"Error reading from cache: {e}")
        return None

# 读取：列表或字典
async def get_json_cache(key: str):
    try:
        data = await redis_client.get(key)
        if data:
            return json.loads(data)
        return None
    except Exception as e:
        print(f"Error reading from cache: {e}")
        return None

# 设置缓存 setex(key,expire,value)-- key为键，expire为过期时间，单位为秒，value为值
async def set_cache(key: str, value: Any, expire: int = 3600):
    try:
        if isinstance(value, (dict, list)):
            # 转字符串再存
            value = json.dumps(value, ensure_ascii=False) # 保留中文
        await redis_client.set(key, value, expire)
        return True
    except Exception as e:
        print(f"Error writing to cache: {e}")
        return False




