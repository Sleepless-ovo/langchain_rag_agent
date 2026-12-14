"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 14:33
@Desc    : 
@Version : 1.0
"""

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import InMemorySaver

short_memory=PostgresSaver()
print(short_memory)

