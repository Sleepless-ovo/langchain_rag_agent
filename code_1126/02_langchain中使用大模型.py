"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 09:32
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("SenseNova_API_KEY"),
    base_url=os.getenv("SenseNova_BASE_URL"),
    model_provider="openai"
)

# result = model.invoke("你好")
# print(result.content)

# 流式输出
# result = model.stream("你好")
# for chunk in result:
#     if chunk.content:
#         print(chunk.content, end="", flush=True)
#     print()

# 批处理
result = model.batch(
    ["你好",
    "你会什么？",
    "介绍一下langchain"]
)
for res in result:
    print(res.content)

















