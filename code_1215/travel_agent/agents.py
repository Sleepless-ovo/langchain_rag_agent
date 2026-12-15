"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 10:40
@Desc    : 
@Version : 1.0
"""

from deepagents.backends import LocalShellBackend
from langchain.agents.structured_output import ToolStrategy
from agent_state import State,ScenicSpotCandidate,Preferences,MealCandidate
from deepagents import create_deep_agent
from llm import llm
from langchain.mcp import MCPAdapter

backend = LocalShellBackend(
    root_dir=r"D:\ai2026\code\rag_langchain_code\code_1215\travel_agent",
    virtual_mode=True,
    inherit_env=True,
)
from pydantic import BaseModel, Field
from typing import Literal

class travel_agent_response(BaseModel):
    intent: Literal["new", "modify", "query", "preferences"] = Field(description="用户意图")
    changes: dict = Field(description="用户变化字段")
    prefs: Preferences = Field(default_factory=Preferences, description="用户偏好")
    location: str | None = Field(default=None, description="出发或游览城市，用户未提及则为空")
    date: str | None = Field(default=None, description="游览日期或时段，用户未提及则为空")
    reply: str = Field(description="回复或追问内容")

def travel_agent(State):
    print("====================")
    print("travel_agent运行前状态")
    print(State)
    print("====================")
    agent = create_deep_agent(
        model=llm,
        tools=[],
        system_prompt="""
            你是旅行管家agent，你的任务是根据用户需求，识别新规划、局部修改、只读追问和偏好管理。把自然语言转成约束并回答追问。
            交给主图的结果是：意图、变化字段、偏好与追问答复。
        """,
        skills=["./SKILLS/trip-brief"],
        backend=backend,
        response_format=ToolStrategy(travel_agent_response)  # 结构化输出
    )
    result=agent.invoke({"messages":[{"role":"user","content":State["query"]}]})

    State["intent"] = result["structured_response"].intent
    State["changes"] = result["structured_response"].changes
    State["prefs"] = result["structured_response"].prefs
    State["reply"] = result["structured_response"].reply
    State["location"] = result["structured_response"].location
    State["date"] = result["structured_response"].date
    print("====================")
    print("travel_agent运行后状态")
    print(State)
    print("====================")
    return State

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
    candidates:list[ScenicSpotCandidate]=Field(description="景点候选列表")

SCENIC_TOOL_NAMES = {"maps_text_search", "maps_around_search", "maps_search_detail"}

async def scenic_spot_filter_agent(State):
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
        weather_info = State["weather_info"]
        input_text = State["query"] + f", {weather_info.day}, {weather_info.night}, 最高气温:{weather_info.high}, 最低气温:{weather_info.low}, {weather_info.wind}风, {weather_info.scale}级"
        result = await agent.ainvoke({"messages":[{"role":"user","content":input_text}]})

        return {"candidates": result["structured_response"].candidates}

# 美食与休息 agent
class food_restaurant_agent_response(BaseModel):
    meals: list[MealCandidate] = Field(description="餐饮候选，每类最多 2 个")

food_config = config  # 复用高德 MCP 配置

MEAL_TOOL_NAMES = {"maps_text_search", "maps_around_search", "maps_search_detail"}

async def food_restaurant_agent(State):
    async with MCPAdapter(food_config) as mcp_adapter:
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

        prefs = State["prefs"]
        weather_info = State["weather_info"]
        budget_text = f"{prefs.budget}元/人" if prefs.budget is not None else "未提供"
        input_text = (
            f"{State['query']}, "
            f"忌口：{prefs.diet}, 预算：{budget_text}, "
            f"天气：白天{weather_info.day}，晚上{weather_info.night}，"
            f"{weather_info.high}/{weather_info.low}，{weather_info.wind}{weather_info.scale}级"
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": input_text}]})
        return {"meals": result["structured_response"].meals}


# 路线规划 agent
def route_planning_agent(state:State):
    pass


from agent_state import CollectResult

COLLECT_PROMPT = """
你是旅行信息收集助手。根据用户本轮输入，抽取以下字段：
location（出发或游览城市）、date（日期或时段）、people（人数）、budget（人均预算，元）、prefs（景点或饮食偏好）。
规则：
1. 只抽取用户本轮明确提到的内容，未提到的字段一律输出空值，不要猜测，不要沿用历史。
2. 金额统一为人均元数；用户说"总预算"时，在 reply 中追问是否为人均。
3. reply：如果此时信息不全，追问缺少的必填项（location、date、people、budget）；如果已齐全，简短确认。
4. 每轮只追问一次，最多问两个问题。
"""

collect_llm = llm.with_structured_output(CollectResult)

async def collect_info(input_text: str, trip: dict):
    # 把已确认的信息告诉模型，方便它生成合适的追问，但抽取时仍只抽本轮内容
    known = "、".join(f"{k}={v}" for k, v in trip.items() if v not in (None, "", [])) or "无"
    result: CollectResult = await collect_llm.ainvoke([
        {"role": "system", "content": COLLECT_PROMPT},
        {"role": "user", "content": f"已确认信息：{known}\n本轮输入：{input_text}"},
    ])
    new_fields = result.model_dump(exclude={"reply"})
    return new_fields, result.reply