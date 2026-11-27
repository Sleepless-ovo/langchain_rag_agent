"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 15:47
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import OpenAIEmbeddings

embedding_model=OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False, #长文本检查
)

result = embedding_model.embed_query("你好")
print("向量的维度为",len(result))
print(result)
