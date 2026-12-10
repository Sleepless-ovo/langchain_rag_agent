"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 11:29
@Desc    : 
@Version : 1.0
"""

from langchain.mcp import MCPAdapter
import asyncio

# config = {
#   "mcpServers": {
#     "bing-cn-mcp-server": {
#       "type": "streamable_http",
#       "url": "https://mcp.api-inference.modelscope.net/80f5b3bac13249/mcp"
#     }
#   }
# }
config={
    "mcpServers": {
        "forum": {
            "url": "https://mcp.openweathermap.org/mcp",
            "headers": {"Authorization": "Bearer 60368185aceffb31c304c761bc5d279f"}
        },
        "bing-cn-mcp-server": {
            "type": "streamable_http",
            "url": "https://mcp.api-inference.modelscope.net/80f5b3bac13249/mcp"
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