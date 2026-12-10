"""toutiao 新闻库的 MCP Server。

把「查分类 / 搜新闻」暴露成标准 MCP 工具，任何支持 MCP 的客户端
（Claude Desktop、Cursor、VS Code）都能直接调用，客户端一行代码都不用改。

怎么跑：不是手动 python 起它，而是被客户端当子进程拉起来（stdio 传输）。
自测：python mcp_selftest.py
"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from mcp.server.mcpserver import MCPServer

from config.db_conf import ASYNC_DATABASE_URL
from crud import news as news_crud

# ── 为什么这里不用 config.db_conf 里的 AsyncSessionLocal？两个原因 ──
#
# ① echo=True 会把每句 SQL 打到日志里。stdio 协议规定「标准输出只能走 JSON-RPC」，
#    多余输出会冲乱协议流；就算走的是 stderr 不致命，也会把输出淹掉。
#    注意 echo 不是靠 logger 级别控制的，改 logging 没用，只能建引擎时就不开。
#
# ② Web 服务要长期挂着，连接池复用划算；MCP server 是「被拉起来、问几次、就退出」的，
#    用 NullPool（用一次开一次、用完立刻关）反而更干净，
#    能避免进程退出时事件循环已关闭、连接对象被 GC 时抛 "Event loop is closed"。
mcp_engine = create_async_engine(
    ASYNC_DATABASE_URL,  # 复用你 config 里的连接串
    echo=False,  # 关键：不开 SQL 回显，否则会污染 stdio
    poolclass=NullPool,  # 不缓存连接，短命进程专用
)

# async_sessionmaker 是「会话工厂」：调一次 McpSession() 就产出一个 AsyncSession
McpSession = async_sessionmaker(mcp_engine, class_=AsyncSession, expire_on_commit=False)

# MCPServer：服务对象本身。name 是身份标识，客户端握手时会看到这个名字
mcp = MCPServer(name="toutiao-news")

@mcp.tool()
async def list_categories() -> list[dict]:
    """列出全部新闻分类及其 id。

        当用户问「有哪些分类」「一共几个频道」时调用。
        返回示例：[{"id": 7, "name": "科技"}, ...]
        """
    # 自己开会话：MCP 是独立进程，没有 FastAPI 的 Depends 依赖注入可用
    async with McpSession() as db:
        cats = await news_crud.get_categories(db)
        return [{"id": c.id, "name": c.name} for c in cats]

@mcp.tool()
async def search_news(keyword: str = "", category_id: int = 0, limit: int = 5) -> list[dict]:
    """按关键词搜索新闻，可按分类过滤。

    Args:
        keyword: 关键词，对新闻标题做模糊匹配（标题含这个词就算命中）。留空表示不按关键词过滤
        category_id: 分类 id，传 0 表示不限分类。可先调 list_categories 拿 id
        limit: 最多返回几条，默认 5。服务端硬上限 5 条，也不支持翻页
    """
    async with McpSession() as db:
        rows = await news_crud.search_news(
            db, keyword=keyword, category_id=category_id, limit=limit
        )
        return [
            {
                "id": n.id,
                "title": n.title,
                "author": n.author,
                "views": n.views,
                "category_id": n.category_id,
                "publish_time": n.publish_time.strftime("%Y-%m-%d %H:%M") if n.publish_time else "",
            }
            for n in rows
        ]


if __name__ == "__main__":
    # 默认 stdio：循环读标准输入的 JSON-RPC 请求 -> 执行工具 -> 结果写标准输出
    mcp.run()
