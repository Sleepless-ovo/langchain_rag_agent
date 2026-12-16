"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 10:40
@Desc    : 
@Version : 1.0
"""

from deepagents.backends import LocalShellBackend
from langchain.agents.structured_output import ToolStrategy
from agent_state import State, ScenicSpotCandidate, Preferences, MealCandidate, TripChanges, merge_trip, trip_text
from deepagents import create_deep_agent
from llm import llm
from langchain.mcp import MCPAdapter
from pydantic import BaseModel, Field
from typing import Literal

backend = LocalShellBackend(
    root_dir=r"D:\ai2026\code\rag_langchain_code\code_1215\travel_agent",
    virtual_mode=True,
    inherit_env=True,
)

# ============ 高德 MCP 配置 ============
config = {
  "mcpServers": {
    "amap-maps": {
      "type": "streamable_http",
      "url": "https://mcp.api-inference.modelscope.net/ca0b0e95b2454d/mcp"
    }
  }
}

# 景点筛选 agent
class scenic_spot_filter_agent_response(BaseModel):
    candidates: list[ScenicSpotCandidate] = Field(description="景点候选列表")

SCENIC_TOOL_NAMES = {"maps_text_search", "maps_around_search", "maps_search_detail"}

async def scenic_spot_filter_agent(state:State):
    async with MCPAdapter(config) as mcp_adapter:
        tools = await mcp_adapter.list_tools()
        scenic_tools = [t for t in tools if t.name in SCENIC_TOOL_NAMES]

        agent = create_deep_agent(
            model=llm,
            tools=scenic_tools,
            system_prompt="""
                你是景点筛选 agent，你的任务是根据用户需求，综合天气、同行人和游览时间，寻找室外景点与室内代替点。
                可以使用的工具与Skill: 高德关键词搜索、周边搜索和详情查询，'place-selection'技能
                交给主图的结果是：最多 3 个候选，附地点 ID、坐标、地址和来源。开放与预约另行核实。
            """,
            skills=['./SKILLS/place-selection'],
            backend=backend,
            response_format=ToolStrategy(scenic_spot_filter_agent_response)  # 结构化输出
        )

        trip = state["trip"]
        prefs = state["prefs"]
        weather_info = state["weather_info"]
        place_text = f"，景点偏好：{prefs.place}" if prefs.place else ""
        input_text = (
            f"{trip_text(trip)}{place_text}。需求：{state['query']}。"
            f"天气：白天{weather_info.day}，晚上{weather_info.night}，"
            f"最高气温{weather_info.high}，最低气温{weather_info.low}，"
            f"{weather_info.wind}风{weather_info.scale}级"
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": input_text}]})
        return {"candidates": result["structured_response"].candidates}

# 美食与休息 agent
class food_restaurant_agent_response(BaseModel):
    meals: list[MealCandidate] = Field(description="餐饮候选，每类最多 2 个")

MEAL_TOOL_NAMES = {"maps_text_search", "maps_around_search", "maps_search_detail"}

async def food_restaurant_agent(state:State):
    async with MCPAdapter(config) as mcp_adapter:
        tools = await mcp_adapter.list_tools()
        meal_tools = [t for t in tools if t.name in MEAL_TOOL_NAMES]

        agent = create_deep_agent(
            model=llm,
            tools=meal_tools,
            system_prompt="""
                你是美食与休息 agent，任务是根据用户需求，在游览区域内寻找合适的午饭、茶歇和休息地点，考虑忌口、预算和绕行。
                可以使用的工具与 Skill：高德关键词搜索、周边搜索和详情查询，'food-and-rest' 技能。
                交给主图的结果是：每类最多 2 个候选，附位置、人均参考价及来源，缺失价格标为未知。
            """,
            skills=["./SKILLS/food-and-rest"],
            backend=backend,
            response_format=ToolStrategy(food_restaurant_agent_response),
        )

        trip = state["trip"]
        prefs = state["prefs"]
        weather_info = state["weather_info"]
        budget_text = f"{prefs.budget}元/人" if prefs.budget is not None else "未提供"
        input_text = (
            f"{trip_text(trip)}。需求：{state['query']}。"
            f"忌口或饮食偏好：{prefs.diet or '无'}，预算：{budget_text}。"
            f"天气：白天{weather_info.day}，晚上{weather_info.night}，"
            f"{weather_info.high}/{weather_info.low}，{weather_info.wind}风{weather_info.scale}级"
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": input_text}]})
        return {"meals": result["structured_response"].meals}

