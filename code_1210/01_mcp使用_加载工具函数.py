"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 11:02
@Desc    : 
@Version : 1.0
"""

from langchain.mcp import MCPAdapter
import asyncio

# 1.加载mcp中的工具
# adapter = MCPAdapter("")
# tools = adapter.list_tools()
# print(tools)
# 通过url加载mcp中的工具
# async def main():
#     async with MCPAdapter("https://mcp.api-inference.modelscope.net/336f23a06b9b4f/mcp") as adapter:
#         tools = await adapter.list_tools()
#         for tool in tools:
#             print(tool.name)
#
# if __name__ == "__main__":
#     asyncio.run(main())

# 2.通过配置文件加载mcp中的工具
config= {
  "mcpServers": {
    "XingYuWeather": {
      "type": "streamable_http",
      "url": "https://mcp.api-inference.modelscope.net/336f23a06b9b4f/mcp"
    }
  }
}
async def main():
    async with MCPAdapter(config) as adapter:
        tools = await adapter.list_tools()
        for tool in tools:
            print(tool.name)

if __name__ == "__main__":
    asyncio.run(main())