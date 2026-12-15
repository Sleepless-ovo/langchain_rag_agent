"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 09:41
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
from agent_state import WeatherResponse
load_dotenv(override=True)
from langgraph.graph import StateGraph,END,START
from agents import travel_agent,food_restaurant_agent,scenic_spot_filter_agent,route_planning_agent,collect_info
from agent_state import State,merge_trip,is_ready
from langchain.agents import create_agent
from llm import llm
import requests
from langchain.agents.structured_output import ToolStrategy

graph = StateGraph(State)


# 天气查询工具
def weather_tool(city:str):
    """
    查询天气信息
    :param city: 城市名称
    :return: 天气信息
    """
    url = "https://api.seniverse.com/v3/weather/daily.json"
    params = {
        "key": os.getenv("ZHIXIN_API_KEY"),
        "location": city,
    }

    result = requests.post(url=url, params=params).json()
    try:
        day_weather_condition = result["results"][0]["daily"][0]["text_day"]
        night_weather_condition = result["results"][0]["daily"][0]["text_night"]
        high_temperature = result["results"][0]["daily"][0]["high"]
        low_temperature = result["results"][0]["daily"][0]["low"]
        wind_direction = result["results"][0]["daily"][0]["wind_direction"]
        wind_scale = result["results"][0]["daily"][0]["wind_scale"]
        return f"""{city}，白天天气情况：{day_weather_condition}，晚上天气情况：{night_weather_condition}，
                气温{low_temperature}~{high_temperature}摄氏度，{wind_direction}风{wind_scale}级"""
    except:
        return f"{city}:查询天气信息失败"

# 天气查询
def get_weather(state: State):
    changes = state.get("changes") or {}
    location = state.get("location")
    date = state.get("date") or ""
    if not location:
        return state
    input_date_place = f"{location} {date}".strip()

    weather_agent = create_agent(
        model=llm,
        tools=[weather_tool],
        system_prompt="你是一个天气查询助手，根据用户的输入，查询指定城市的天气信息",
        response_format=ToolStrategy(WeatherResponse),
    )
    result = weather_agent.invoke({"messages": [{"role": "user", "content": input_date_place}]})
    state["weather_info"] = result["structured_response"]
    return state

# 天气查询 路由规划函数
def router_func(state: State):
    intent = state["intent"]
    if intent in ("new", "modify"):
        if state.get("location"):
            return "weather"
        return "end"   # 缺地点：reply 已经是追问内容，直接返回给用户
    return "end"

# 天气查询后 景点筛选和美食与休息agent 并列执行
def router_place_func(state:State):
    return ["places","meals"]

# 合并 景点美食
def merge_spot_food(state: State):
    candidates = state.get("candidates") or []
    meals = state.get("meals") or []
    return {
        "candidates": candidates[:3],
        "meals": meals,
    }

# 路线 路由规划
def router_planning_func(state:State):
    return "pass"

# 添加节点
graph.add_node("travel_agent", travel_agent)
graph.add_node("scenic_spot_filter", scenic_spot_filter_agent)
graph.add_node("food_restaurant", food_restaurant_agent)
graph.add_node("route_planning", route_planning_agent)
graph.add_node("merge_spot_food", merge_spot_food)
graph.add_node("get_weather",get_weather)

# 添加边
graph.set_entry_point("travel_agent")
graph.add_conditional_edges("travel_agent",router_func,
                            {
                                "weather":"get_weather",
                                "end":END
                            })
graph.add_conditional_edges("get_weather", router_place_func,
                            {
                                "places":"scenic_spot_filter",
                                "meals":"food_restaurant",
                            })
graph.add_edge("scenic_spot_filter","merge_spot_food")
graph.add_edge("food_restaurant","merge_spot_food")
graph.add_edge("merge_spot_food","route_planning")

graph.add_conditional_edges("route_planning", router_planning_func,
                            {
                                "pass":END,
                                "reject":"route_planning",
                                "max_retries":END,
                            })

async def main():
    # 编译
    agent = graph.compile()
    trip = {}
    print("=============旅行规划Agent启动成功============")
    while True:
        input_text = input("请输入你的需求: ").strip()
        if input_text == "退出":
            print("bye bye ~~")
            break
        if not input_text:
            print("请输入有效需求")
            continue

        # 1. 把本轮输入合并进 trip
        new_fields, reply = await collect_info(input_text, trip)
        trip = merge_trip(trip, new_fields)
        print(">>> 本轮抽取:", new_fields)
        print(">>> trip:", trip)

        # 2. 信息不齐，直接追问，不进图
        if not is_ready(trip):
            print(reply)
            continue

        # 3. 信息齐全，才运行规划图
        result = await agent.ainvoke({"query": input_text, **trip})
        print(result.get("reply") or result)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())

