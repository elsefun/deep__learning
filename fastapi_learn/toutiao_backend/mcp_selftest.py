"""自测客户端：验证 mcp_server.py 能不能真的跑通。

直接 python mcp_selftest.py 即可，不用启动 FastAPI。
结果同时写进 mcp_test_result.txt（UTF-8），避免控制台编码把中文搞成乱码。
"""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "mcp_server.py")
OUT = os.path.join(HERE, "mcp_test_result.txt")

lines = []


def log(s=""):
    print(s)
    lines.append(s)


def show(result, limit=600):
    """工具返回的 content 是一个列表，每项对应一条数据，要全部打出来"""
    log(f"（返回 {len(result.content)} 项, is_error={result.is_error}）")
    for i, item in enumerate(result.content, 1):
        log(f"  [{i}] {item.text[:200]}")


async def main():
    # 启动配方：cwd 必须是项目根，因为 mcp_server.py 里要 import config / crud
    params = StdioServerParameters(command=sys.executable, args=[SERVER], cwd=HERE)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            log(f"握手成功 | server={init.server_info.name} | 协议={init.protocol_version}")

            tools = await session.list_tools()
            log("\n=== 工具清单 ===")
            for t in tools.tools:
                props = t.input_schema.get("properties", {})
                log(f"- {t.name}")
                log(f"    说明: {(t.description or '').splitlines()[0]}")
                log(f"    参数: {list(props.keys()) or '无'}")

            log("\n=== 调用 1: list_categories ===")
            show(await session.call_tool("list_categories", {}))

            log("\n=== 调用 2: search_news(keyword='科技', limit=3) ===")
            show(await session.call_tool("search_news", {"keyword": "科技", "limit": 3}))

            log("\n=== 调用 3: search_news(category_id=7, limit=3) 不带关键词 ===")
            show(await session.call_tool("search_news", {"category_id": 7, "limit": 3}))

            log("\n=== 调用 4: 故意传 limit=100，验证硬上限是不是 5 条 ===")
            show(await session.call_tool("search_news", {"limit": 100}))

            log("\n=== 调用 5: 故意传 limit=0，验证会不会被钳成 1 条 ===")
            show(await session.call_tool("search_news", {"limit": 0}))


if __name__ == "__main__":
    asyncio.run(main())
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n(已写入 {OUT})")
