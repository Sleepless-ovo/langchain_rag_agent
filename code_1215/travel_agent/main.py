"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 09:41
@Desc    : 主图：A1 入口 -> 天气 -> A2/A3 并行 -> 合并 -> A4（含修正循环）
           局部修改时，天气、景点、餐饮里没变的部分直接复用上一轮的结果，不再调用模型。
@Version : 1.3
"""

import os
import re
import requests
from dotenv import load_dotenv
load_dotenv(override=True)

from langgraph.graph import StateGraph, END
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from agent_state import State, WeatherResponse, is_ready
from agents import food_restaurant_agent, scenic_spot_filter_agent
from trip_agent import travel_agent, apply_exclusions
from route_agent import route_planning_agent, router_planning_func
from debug_tools import save_snapshot
from llm import llm

graph = StateGraph(State)


# 天气查询工具
def weather_tool(city: str, day_offset: int = 0):
    """
    查询天气信息
    :param city: 城市名称
    :param day_offset: 0=今天，1=明天，2=后天
    """
    url = "https://api.seniverse.com/v3/weather/daily.json"
    params = {
        "key": os.getenv("ZHIXIN_API_KEY"),
        "location": city,
    }

    result = requests.post(url=url, params=params).json()
    try:
        daily = result["results"][0]["daily"][day_offset]
        day_weather_condition = daily["text_day"]
        night_weather_condition = daily["text_night"]
        high_temperature = daily["high"]
        low_temperature = daily["low"]
        wind_direction = daily["wind_direction"]
        wind_scale = daily["wind_scale"]

        return f"""{city}，白天天气情况：{day_weather_condition}，晚上天气情况：{night_weather_condition}，
                气温{low_temperature}~{high_temperature}摄氏度，{wind_direction}风{wind_scale}级"""
    except Exception as e:
        print(">>> 天气查询失败:", repr(e), "| 接口返回:", result)
        return f"{city}:查询天气信息失败"


# 天气查询节点：只读 trip，只写 weather_info；城市和日期没变时复用上一轮的天气
def get_weather(state: State):
    if "weather" not in (state.get("redo") or []) and state.get("weather_info"):
        print(">>> 复用上一轮的天气，不再查询")
        return {}
    trip = state["trip"]
    input_date_place = f"{trip['location']} {trip.get('date') or ''}".strip()

    weather_agent = create_agent(
        model=llm,
        tools=[weather_tool],
        system_prompt="你是一个天气查询助手，根据用户的输入，查询指定城市的天气信息;用户说今天就传 day_offset=0，明天传day_offset=1，后天传day_offset=2",
        response_format=ToolStrategy(WeatherResponse),
    )
    result = weather_agent.invoke({"messages": [{"role": "user", "content": input_date_place}]})
    return {"weather_info": result["structured_response"]}


# A1 之后的路由：新规划/修改且信息齐全才查天气，否则直接结束（reply 即追问或答复）
def router_func(state: State):
    if state["intent"] in ("new", "modify") and is_ready(state["trip"]):
        return "weather"
    return "end"


# 天气查询后 景点筛选和美食与休息agent 并列执行
def router_place_func(state: State):
    return ["places", "meals"]


def reuse_or_run(stage: str, label: str, field: str, fn):
    """包装 A2 / A3：该阶段不在 redo 里且已有上一轮的结果，就直接复用，不调用模型。
    需要重查时，把用户不想要的地点追加到需求里，避免再推荐同一家。"""
    async def node(state: State):
        if stage not in (state.get("redo") or []) and state.get(field):
            print(f">>> 复用上一轮的{label}，不调用模型")
            return {}
        avoid = (state.get("trip") or {}).get("avoid") or []
        if avoid:
            state = {**state, "query": state["query"] + "。不要推荐：" + "、".join(avoid)}
        return await fn(state)
    return node


def meals_node(fn):
    """包装 A3：不需要重查就复用；只需要换某一类（如午饭）时，保留其他类别（如已确定的茶歇）不变。"""
    async def node(state: State):
        cached = state.get("meals") or []
        if "meals" not in (state.get("redo") or []) and cached:
            print(">>> 复用上一轮的餐饮候选，不调用模型")
            return {}
        avoid = (state.get("trip") or {}).get("avoid") or []
        cats = state.get("redo_meal_cats") or []
        extra = ("。不要推荐：" + "、".join(avoid)) if avoid else ""
        if cats and cached:
            extra += "。只需要重新推荐这些类别：" + "、".join(cats)
        result = await fn({**state, "query": state["query"] + extra} if extra else state)
        if cats and cached:
            hit = lambda m: any(c in m.category for c in cats)
            keep = [m for m in cached if not hit(m) and m.name not in avoid]
            print(f">>> 餐饮只重查 {cats}，其余类别保持不变：{[m.name for m in keep]}")
            return {"meals": keep + [m for m in result["meals"] if hit(m)]}
        return result
    return node


# 合并 景点美食：过滤无效坐标、超预算餐厅、用户不要的地点和已完成的类别，景点最多 3 个
COORD = re.compile(r"^\d{2,3}\.\d+,\d{1,2}\.\d+$")


def merge_spot_food(state: State):
    budget = state["prefs"].budget
    candidates = [c for c in (state.get("candidates") or []) if COORD.match(c.location)]
    meals = []
    for m in state.get("meals") or []:
        if not COORD.match(m.location):
            continue   # 坐标无效，A4 用不了
        if budget is not None and m.price_per_person is not None and m.price_per_person > budget:
            continue   # 超过人均预算
        meals.append(m)
    candidates, meals = apply_exclusions(state["trip"], candidates, meals)
    return {"candidates": candidates[:3], "meals": meals}


# 添加节点
graph.add_node("travel_agent", travel_agent)
graph.add_node("scenic_spot_filter", reuse_or_run("scenic", "景点候选", "candidates", scenic_spot_filter_agent))
graph.add_node("food_restaurant", meals_node(food_restaurant_agent))
graph.add_node("route_planning", route_planning_agent)
graph.add_node("merge_spot_food", merge_spot_food)
graph.add_node("get_weather", get_weather)

# 添加边
graph.set_entry_point("travel_agent")
graph.add_conditional_edges("travel_agent", router_func,
                            {
                                "weather": "get_weather",
                                "end": END,
                            })
graph.add_conditional_edges("get_weather", router_place_func,
                            {
                                "places": "scenic_spot_filter",
                                "meals": "food_restaurant",
                            })
graph.add_edge(["scenic_spot_filter", "food_restaurant"], "merge_spot_food")
graph.add_edge("merge_spot_food", "route_planning")

graph.add_conditional_edges("route_planning", router_planning_func,
                            {
                                "pass": END,
                                "reject": "route_planning",
                                "max_retries": END,
                            })

# 跨轮保留的结果：下一轮作为初始状态传回图里，没变的部分就能复用
PERSIST = ("trip", "weather_info", "candidates", "meals", "route")


async def main():
    # 编译
    agent = graph.compile()
    session = {}   # 跨轮保存的行程事实和上一轮的结果，由主循环保管
    print("=============旅行规划Agent启动成功============")
    while True:
        input_text = input("请输入你的需求: ").strip()
        if input_text == "退出":
            print("bye bye ~~")
            break
        if not input_text:
            print("请输入有效需求")
            continue

        prev_route = session.get("route")
        result = await agent.ainvoke({"query": input_text, **session})
        session.update({k: result[k] for k in PERSIST if result.get(k) is not None})
        print(">>> intent:", result.get("intent"), "| redo:", result.get("redo"))
        print(">>> route_attempts:", result.get("route_attempts"), "| conflicts:", result.get("conflicts"))
        print(result["reply"])

        if result.get("route_attempts"):   # A4 跑过：保存快照，之后可用 replay_a4.py 只重跑 A4
            try:
                save_snapshot({
                    "query": input_text, "intent": result.get("intent"), "trip": result["trip"],
                    "prefs": result.get("prefs"), "weather_info": result.get("weather_info"),
                    "candidates": result.get("candidates"), "meals": result.get("meals"),
                    "route": prev_route,
                })
            except Exception as e:
                print(">>> 快照保存失败:", repr(e))


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())