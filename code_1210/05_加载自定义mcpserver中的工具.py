"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 14:18
@Desc    : 
@Version : 1.0
"""

from fastmcp import Client
from langchain.mcp import MCPAdapter
import asyncio

async def main():
    async with MCPAdapter("http://127.0.0.1:8005/mcp") as adapter:
        tools = await adapter.list_tools()
        for tool in tools:
            print(tool.name)

if __name__ == "__main__":
    asyncio.run(main())