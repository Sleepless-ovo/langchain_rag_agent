"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 10:51
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    extra_body={"thinking":{"type":"disabled"}},
    profile={"structured_output": True},
    max_retries=6,
)

if __name__ == "__main__":
    print(llm.invoke("你好"))