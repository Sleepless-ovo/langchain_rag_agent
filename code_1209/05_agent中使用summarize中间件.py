"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/9 15:44
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient
from langchain.agents.middleware import (
    SummarizationMiddleware)


# 1.搜索工具
@tool
def search(query:str)->str:
    """
    搜索工具，用于搜索互联网上的信息。
    :param query: 搜索查询
    :return: 搜索结果
    """
    try:
        tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = tavily_client.search(query, max_results=1)

        return response["results"][0]["content"]
    except:
        return "搜索失败"

# 2.计算工具
@tool
def calculate(expression:str)->str:
    """
    计算工具，用于计算简单的数学表达式。
    :param expression: 数学表达式
    :return: 计算结果
    """
    try:
        allowed = set("0123456789.+-*/()")
        if all(char in allowed for char in expression):
            result = eval(expression)
            return f"计算结果为：{result}"
        else:
            return "表达式包含不允许字符"
    except Exception as e:
        return f"计算失败：{str(e)}"

# 3.文件写入工具
@tool
def write_file(file_name:str,content:str)->str:
    """
    文件写入工具，用于将内容写入指定文件。
    :param file_name: 文件名
    :param content: 要写入的内容
    :return: 写入结果
    """
    try:
        with open(file_name, "w", encoding="utf-8") as fp:
            fp.write(content)
        return f"文件{file_name}写入成功"
    except:
        return "文件写入失败"

# 系统提示词
SYSTEM_PROMPT = """
    你是一个专业的助手，请合理使用工具，一步一步完成任务，不要编造信息。
"""

# 大模型配置
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    profile={"max_input_tokens":8000},  # 设置最大输入token数为8000
    extra_body={"thinking_config":{"type": "disabled"}},
)

# 对话记忆
memory = InMemorySaver()

summarization_middleware = SummarizationMiddleware(
    model=llm,
    trigger=("tokens",1000),
    keep=("tokens",300)
)

# 创建智能体
agent = create_agent(
    model=llm,
    tools=[search, calculate, write_file],
    system_prompt=SYSTEM_PROMPT,  # 系统提示词
    checkpointer=memory,  # 对话记忆
    middleware=[summarization_middleware]
)

while True:
    input_text = input("请输入你的问题: ")
    if input_text == "退出":
        break
    result = agent.invoke(
        {"messages": [{"role": "user", "content": input_text}]},
        config={"configurable": {"thread_id": "123"}}
    )
    print(result["messages"][-1].content)
