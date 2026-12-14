"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/11 10:52
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain.mcp import MCPAdapter
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langchain_openai import ChatOpenAI


llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    # extra_body={"thinking": {"type": "disabled"}}  # 关闭模型思考
)

backend = LocalShellBackend(
    root_dir=r"D:\SKILLS",
    virtual_mode=True,
    inherit_env=True,
)

config = {
    "mcpServers": {
        "amap-maps": {
          "type": "streamable_http",
          "url": "https://mcp.api-inference.modelscope.net/d4b743e296b44b/mcp"
        },
        "mcp_tool": {
          "type": "streamable_http",
          "url": "https://mcp.api-inference.modelscope.net/4f6a22ad00794d/mcp"
        }
    }
}

async def main():
    async with MCPAdapter(config) as mcp_adapter:
        tools = await mcp_adapter.list_tools()

    agent = create_deep_agent(
        model=llm,
        tools=tools,  # agent使用工具
        system_prompt="你是一个全能的助手，合理使用工具完成任务。",
        skills=[r"D:\SKILLS"],
        backend=backend,
    )

    while True:
        input_text = input("请输入你的问题: ").strip()
        if input_text == "退出":
            break

        if input_text:
            result = await agent.ainvoke({"messages": [{"role":"user","content":input_text}]})
            print(result["messages"][-1].content)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())