"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 15:47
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
    :param expression: 数学表达式,只包含数字、加减乘除、括号、小数点,不包含空格等其他字符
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
    extra_body={"thinking_config":{"type": "disabled"}},
)

# 对话记忆
memory = InMemorySaver()

# 创建智能体
agent = create_agent(
    model=llm,
    tools=[search, calculate, write_file],
    system_prompt=SYSTEM_PROMPT,  # 系统提示词
    checkpointer=memory,  # 对话记忆
)

while True:
    input_text = input("请输入你的问题: ")
    if input_text == "退出":
        break
    # 流式输出
    print("思考中...")
    result = agent.stream(
        {"messages": [{"role": "user", "content": input_text}]},
        config={"configurable": {"thread_id": "123"}},
        stream_mode="values",
    )
    # 打印流式输出结果
    # for chunk in result:
    #     mes = chunk["messages"][-1]
    #     if hasattr(mes, "content") and mes.content:
    #         print(mes.content, end="", flush=True)
    #     print()
    step_num = 0
    for step in agent.stream(
        {"messages": [{"role": "user", "content": input_text}]},
        config={"configurable": {"thread_id": "123"}},
        stream_mode="values",
    ):
        step_num += 1

        print("*" * 50)
        msg = step["messages"][-1]
        msg_type = msg.type if hasattr(msg, "type") else "未知类型"
        msg_content = msg.content if hasattr(msg, "content") else ""
        msg_tool_call = msg.tool_calls if hasattr(msg, "tool_calls") else ""
        print(f"第{step_num}步：{msg_type}")

        if msg_content:
            print(f"第{step_num}步结果为：{msg_content}")

        if msg_tool_call:
            print(f"第{step_num}步调用工具：")
            for tool_call in msg_tool_call:
                print(f"调用工具名称：{tool_call['name']}, 参数：{tool_call['args']}")
    print("*" * 50)
    print(f"执行完成，总共{step_num}步")
