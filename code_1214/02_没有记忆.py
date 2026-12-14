"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 17:52
@Desc    : 
@Version : 1.0
"""

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv(override=True)
llm=ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
        )
# 短期记忆
agent=create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个全能的助手，可以回答用户的问题",
)
while True:
    input_text=input("请输入你的问题:").strip()

    if input_text=="退出":
        break
    if input_text:
        result=agent.invoke({
            "messages":[{"role":"user","content":input_text}]
        }
        )
        print(result["messages"][-1].content)

