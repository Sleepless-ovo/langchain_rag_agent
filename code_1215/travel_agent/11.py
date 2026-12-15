"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 22:15
@Desc    : 
@Version : 1.0
"""

import asyncio
from langchain.mcp import MCPAdapter
config = {
  "mcpServers": {
    "amap-maps": {
      "type": "streamable_http",
      "url": "https://mcp.api-inference.modelscope.net/ca0b0e95b2454d/mcp"
    }
  }
}

async def show_tools():
    async with MCPAdapter(config) as mcp_adapter:
        tools = await mcp_adapter.list_tools()
        for i, t in enumerate(tools):
            print(i, t.name)
            print("   描述:", t.description)
            print()

if __name__ == "__main__":
    asyncio.run(show_tools())
