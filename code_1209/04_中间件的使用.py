"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/9 15:35
@Desc    : 
@Version : 1.0
"""

from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
)
from langchain.agents import create_agent



# # 实例化一个中间件
# # 摘要中间件(用于防止上下文爆炸)
# summarization_middleware = SummarizationMiddleware(
#     model=summarize_llm,
#     trigger=[("messages",10), ("token",3000)],  # 触发器
#     keep=[("messages",3), ("fraction",0.2)]  # 保留3条消息/50%的token
# )
#
# agent = create_agent(
#     model=llm,
#     system_prompt="",
#     tools=,
#     middleware=[
#         summarization_middleware,
#     ]
# )






