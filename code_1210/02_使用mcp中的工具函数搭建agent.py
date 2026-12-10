"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 11:10
@Desc    : 
@Version : 1.0
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain.mcp import MCPAdapter
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    # extra_body={"thinking": {"type": "disabled"}}  # 关闭模型思考
)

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
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt="你是天气查询助手，如果用户需要查询天气，可以使用所给工具来查询天气，其他问题请直接回答用户"
        )
        while True:
            input_text = input("请输入你的问题：").strip()
            if input_text == "退出":
                break
            if input_text:  # 确保输入内容不为空
                result = await agent.ainvoke({"messages": [{"role": "user", "content": input_text}]})
                print(result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())