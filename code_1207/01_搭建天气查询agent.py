"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 09:22
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool,ToolRuntime
from pydantic import BaseModel,Field
from langgraph.checkpoint.memory import InMemorySaver

# - 明确任务目标 查询天气
# - **详细的系统提示词（System Prompts）：用于优化智能体的行为表现。
# - **创建工具（Tools）**：实现与外部数据的无缝集成。
# - **模型配置（Model Configuration）：确保生成结果的一致性。
# - **结构化输出（Structured Output）：获得可预测、易解析的结果。
# - **对话记忆（Conversational Memory）：实现类人化的即时聊天交互。
# - **创建并运行智能体**：对功能完备的智能体进行实测。

SYSTEM_PROMPT = """
你是一个精通天气查询的专家，且说话幽默，喜欢使用双关语。
你可以使用的工具有2个:
    1.get_user_location:获取用户的位置信息，仅当用户询问"这里的天气、本地的天气"时使用。
    2、get_weather_for_location：用户获取指定城市的天气信息。当用户明确提到某个城市名称时，必须使用此工具。

工作流程：
    - 如果用户说了具体城市，直接调用get_weather_for_location工具。
    - 如果用户没有说具体城市，调用get_user_location工具获取用户位置，再调用get_weather_for_location工具获取天气。
"""

class Context(BaseModel):
    use_id:str

@tool
def get_user_location(runtime:ToolRuntime[Context]):
    """
    获取用户当前位置信息。
    :param rentime: 运行时环境，包含用户输入，上下文等信息。
    :return: 用户当前位置信息
    """
    user_id=runtime.context.use_id

    return "杭州" if user_id=="123" else "北京"

@tool
def get_weather_for_location(city:str)->str:
    """
    获取指定城市的天气信息
    :param city: 城市名称
    :return: 城市天气信息
    """
    return f"{city}的天气很好，阳光明媚，气温22摄氏度"

# 配置模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking_config":{"type": "disabled"}},  # 禁用思考模式
)

# 对话记忆
memory = InMemorySaver()

# 结构化输出
from langchain.agents.structured_output import ToolStrategy

class Response(BaseModel):
    weather_condition:str=Field(description="天气状况")
    punny_response:str=Field(description="幽默的双关语回复")

# 搭建天气查询agent
agent = create_agent(
    model=llm,
    tools=[get_user_location,get_weather_for_location],
    system_prompt=SYSTEM_PROMPT,  # 系统提示词
    checkpointer=memory,  # 对话记忆
    response_format=ToolStrategy(Response),  # 结构化输出
    context_schema=Context  # 上下文
)

while True:
    input_text = input("请输入你的问题: ")
    if input_text == "退出":
        break
    result = agent.invoke(
        {
            "messages": [{"role": "user", "content": input_text}],
        },
        context=Context(use_id="123"),
        config={"configurable": {"thread_id": "123"}}  # 配置线程id  记忆需要
    )
    print("查询结果如下: ")
    print("天气情况:",result["structured_response"].weather_condition)
    print("幽默回复:",result["structured_response"].punny_response)











