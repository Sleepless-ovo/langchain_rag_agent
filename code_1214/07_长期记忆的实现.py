"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 15:32
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

long_memory = InMemoryStore()
short_memory = InMemorySaver()

llm=ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
)

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个全能的助手，可以回答用户的问题",
    checkpointer=short_memory,
    store=long_memory,
)
