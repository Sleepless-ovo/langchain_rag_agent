"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 10:49
@Desc    : 使用 SummarizationMiddleware 对会话历史做摘要压缩
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware  # 压缩（摘要）中间件
from langgraph.checkpoint.memory import InMemorySaver


# 短期记忆
short_memory = InMemorySaver()

# 配置大模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    # extra_body={"thinking": {"type": "disabled"}}  # 关闭模型思考
)

summarization_middleware = SummarizationMiddleware(
    model=llm,
    trigger=("messages", 5),
    keep=("messages", 2)
    # trigger=("tokens", 8000),
    # keep=("fraction", 0.5)
)

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个全能的助手，可以回答用户的问题",
    checkpointer=short_memory,  # 短期记忆
    # store=long_memory # 长期记忆
    middleware=[summarization_middleware],
)

while True:
    input_text = input("请输入你的问题:").strip()

    if input_text == "退出":
        break
    if input_text:
        result = agent.invoke({
            "messages": [{"role": "user", "content": input_text}]
        },
        config={"configurable": {"thread_id": "1"}}  # 短期记忆
        )
        print("首条消息类型:", type(result["messages"][0]).__name__)
        print(result["messages"][0].content[:60])
        print(result["messages"][-1].content)
        print(f"当前历史消息数: {len(result['messages'])}")  # 观察压缩效果：达到触发点后会回落










