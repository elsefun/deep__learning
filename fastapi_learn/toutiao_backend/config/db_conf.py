
import os
from sqlalchemy.ext.asyncio import async_sessionmaker,AsyncSession, create_async_engine


# 数据库url
ASYNC_DATABASE_URL = os.environ.get(
    "MYSQL_URL",
    "mysql+aiomysql://root@localhost:3306/news_app?charset=utf8mb4")   # 口令走 MYSQL_URL 环境变量

# 创建异步引擎
async_engine = create_async_engine(
    ASYNC_DATABASE_URL,  # 数据库url
    echo=True,           # 是否开启日志
    pool_size=10,        # 连接池大小
    max_overflow=20,     # 连接池最大溢出数
)

# 创建异步会话工厂
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,      # 异步引擎
    class_=AsyncSession,    # 异步会话类
    expire_on_commit=False  # 是否在提交后过期会话
)

# 依赖项，用于获取异步会话
async def get_db():
    # 异步会话
    async with AsyncSessionLocal() as session:
        # 会话提交
        try:
            yield session
            await session.commit()
        # 会话回滚
        except Exception as e:
            await session.rollback()
            raise e
        # 会话关闭
        finally:
            await session.close()

