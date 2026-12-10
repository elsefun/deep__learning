from fastapi import FastAPI
from routers import news, user, favorite, history, ds
from fastapi.middleware.cors import CORSMiddleware
from utils.exceptions import register_exception_handlers

app = FastAPI(title="新闻头条", description="这是一个新闻头条的API", version="0.1.0")

# 注册异常处理
register_exception_handlers(app)


# 添加跨域中间件
app.add_middleware(
    CORSMiddleware,         # 跨域中间件
    allow_origins=["*"],    # 允许所有来源
    allow_credentials=True, # 允许携带cookie
    allow_methods=["*"],    # 允许所有方法
    allow_headers=["*"],    # 允许所有头
)


@app.get("/")

async def root():
    return {"message": "Hello World"}

# 引入新闻模块
app.include_router(news.router)

# 引入用户模块
app.include_router(user.router)

# 引入收藏模块
app.include_router(favorite.router)

# 引入浏览记录模块
app.include_router(history.router)

# 引入ai模块
app.include_router(ds.router)
