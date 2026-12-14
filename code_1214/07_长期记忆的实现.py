"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 15:32
@Desc    : 
@Version : 1.0
"""

from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent

long_memory = InMemoryStore()
short_memory = InMemoryStore()

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个全能的助手，可以回答用户的问题",
    checkpointer=short_memory,
    store=long_memory,

)
