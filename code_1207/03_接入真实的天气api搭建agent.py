"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 11:08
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

import requests
@tool
def get_weather_for_location(city:str,date:str="今天")->str:
    """
    获取指定城市今天、明天、后天的天气信息
    :param city: 城市名称。date:查询日期("今天"、"明天"、"后天")，默认"今天"
    :return: 城市天气信息
    """
    url = "https://api.seniverse.com/v3/weather/daily.json"
    params = {
        "key": os.getenv("ZHIXIN_API_KEY"),
        "location": city
    }
    date_map = {"今天": 0, "明天": 1, "后天": 2}
    result = requests.post(url, params=params)

    try:
        date01 = result.json()["results"][0]["daily"][date_map[date]]["date"]
        day_weather_condition = result.json()["results"][0]["daily"][date_map[date]]["text_day"]
        night_weather_condition = result.json()["results"][0]["daily"][date_map[date]]["text_night"]
        high_temperature = result.json()["results"][0]["daily"][date_map[date]]["high"]
        low_temperature = result.json()["results"][0]["daily"][date_map[date]]["low"]
        wind_direction = result.json()["results"][0]["daily"][date_map[date]]["wind_direction"]
        wind_scale = result.json()["results"][0]["daily"][date_map[date]]["wind_scale"]

        return f"""{city}, {date}({date01})白天天气情况：{day_weather_condition}, 晚上天气情况：{night_weather_condition},
    气温{high_temperature}~{low_temperature}摄氏度，{wind_direction}风{wind_scale}级"""
    except:
        return "查询日期错误，只支持今天、明天、后天3日期"

    # if date == "今天":
    #     date = result["results"][0]["daily"][0]["date"]
    #     day_weather_condition = result["results"][0]["daily"][0]["text_day"]
    #     night_weather_condition = result["results"][0]["daily"][0]["text_night"]
    #     high_temperature= result["results"][0]["daily"][0]["high"]
    #     low_temperature= result["results"][0]["daily"][0]["low"]
    #     wind_direction = result["results"][0]["daily"][0]["wind_direction"]
    #     wind_scale = result["results"][0]["daily"][0]["wind_scale"]
    #
    #     return f"""{city}今天({date})白天的天气是: {day_weather_condition}, 夜晚的天气是: {night_weather_condition},
    #             最高气温{high_temperature}℃, 最低气温{low_temperature}℃, {wind_direction}风{wind_scale}级"""
    # elif date == "明天":
    #     date = result["results"][0]["daily"][1]["date"]
    #     tomorrow_weather_condition = result["results"][0]["daily"][1]["text_day"]
    #     night_weather_condition = result["results"][0]["daily"][1]["text_night"]
    #     high_temperature= result["results"][0]["daily"][1]["high"]
    #     low_temperature= result["results"][0]["daily"][1]["low"]
    #     wind_direction = result["results"][0]["daily"][1]["wind_direction"]
    #     wind_scale = result["results"][0]["daily"][1]["wind_scale"]
    #     return f"""{city}明天({date})白天的天气是: {tomorrow_weather_condition}, 夜晚的天气是: {night_weather_condition},
    #             最高气温{high_temperature}℃, 最低气温{low_temperature}℃, {wind_direction}风{wind_scale}级"""
    # elif date == "后天":
    #     date = result["results"][0]["daily"][2]["date"]
    #     day_after_tomorrow_weather_condition = result["results"][0]["daily"][2]["text_day"]
    #     night_weather_condition = result["results"][0]["daily"][2]["text_night"]
    #     high_temperature= result["results"][0]["daily"][2]["high"]
    #     low_temperature= result["results"][0]["daily"][2]["low"]
    #     wind_direction = result["results"][0]["daily"][2]["wind_direction"]
    #     wind_scale = result["results"][0]["daily"][2]["wind_scale"]
    #     return f"""{city}后天({date})白天的天气是: {day_after_tomorrow_weather_condition}, 夜晚的天气是: {night_weather_condition},
    #             最高气温{high_temperature}℃, 最低气温{low_temperature}℃, {wind_direction}风{wind_scale}级"""
    # else:
    #     return "查询日期错误,只支持查询今天、明天、后天的天气"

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
