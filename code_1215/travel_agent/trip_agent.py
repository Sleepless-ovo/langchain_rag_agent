"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/16
@Desc    : A1 旅行管家：理解本轮输入、更新 trip，并由程序判断哪些结果需要重做。
           局部修改时，没变的分支（天气、景点、餐饮）直接复用上一轮的结果，不再调用模型。
@Version : 1.0
"""

from typing import Literal

from pydantic import BaseModel, Field
from langchain.agents.structured_output import ToolStrategy
from deepagents import create_deep_agent

from agent_state import State, Preferences, TripChanges, merge_trip
from agents import backend
from llm import llm

ALL_STAGES = {"weather", "scenic", "meals"}

# 某个行程事实变了，哪些上一轮的结果就失效了（人数、步行上限只影响 A4，A4 每轮都会重算）
IMPACT = {
    "location": ALL_STAGES,
    "date": ALL_STAGES,
    "place": {"scenic"},
    "diet": {"meals"},
    "budget": {"meals"},
}


# ============ 纯逻辑：更新 trip、判断重做范围、排除地点 ============
def update_trip(old: dict, changes: dict, avoid: list[str], skip: list[str]) -> dict:
    """合并本轮变化。avoid / skip 是累加的；城市或日期换了，之前的"不要"和"已完成"就作废。"""
    trip = merge_trip(old, changes)
    moved = any(old.get(k) is not None and trip.get(k) != old.get(k) for k in ("location", "date"))
    base_avoid = [] if moved else list(old.get("avoid") or [])
    base_skip = [] if moved else list(old.get("skip") or [])
    trip["avoid"] = sorted(set(base_avoid) | set(avoid))
    trip["skip"] = sorted(set(base_skip) | set(skip))
    return trip


def compute_redo(old_trip: dict, new_trip: dict, target: str, avoid: list[str],
                 cached_candidates, cached_meals, cached_weather, skip: list[str] | None = None) -> list[str]:
    """返回需要重新计算的阶段：weather / scenic / meals。没列出的阶段直接复用上一轮的结果。"""
    redo: set[str] = set()
    # 「已经吃完午饭」这类只是去掉某一类，不需要重新查餐饮：模型即使填了 target=meals，只要没有点名换掉
    # 某个已推荐的地点，就当作只调整路线
    if target == "meals" and skip and not any(m.name in set(avoid) for m in cached_meals or []):
        target = "route"
    for field, stages in IMPACT.items():
        if old_trip.get(field) != new_trip.get(field):
            redo |= stages
    if target == "all":
        redo |= ALL_STAGES
    elif target in ("scenic", "meals"):
        redo.add(target)
    names = set(avoid)
    if any(c.name in names for c in cached_candidates or []):
        redo.add("scenic")
    if any(m.name in names for m in cached_meals or []):
        redo.add("meals")
    # 没有缓存的结果必须重新查
    if not cached_weather:
        redo.add("weather")
    if not cached_candidates:
        redo.add("scenic")
    if not cached_meals:
        redo.add("meals")
    return sorted(redo)


def meal_categories_to_redo(old_trip: dict, new_trip: dict, target: str, avoid: list[str], cached_meals) -> list[str]:
    """餐饮需要重查时，只重查哪些类别。返回空列表表示全部类别都重查。
    例如「午饭换一家」只换午饭，已经确定的茶歇保持不变；预算、饮食、城市、日期变了则全部重查。"""
    changed = any(old_trip.get(k) != new_trip.get(k) for k in ("location", "date", "diet", "budget"))
    if changed or target == "all":
        return []
    names = set(avoid)
    return sorted({m.category for m in cached_meals or [] if m.name in names})


def apply_exclusions(trip: dict, candidates: list, meals: list):
    """去掉用户不要的地点，以及用户已经完成的类别（如已经吃完午饭）"""
    avoid = set(trip.get("avoid") or [])
    skip = list(trip.get("skip") or [])
    cands = [c for c in candidates if c.name not in avoid]
    kept = [m for m in meals
            if m.name not in avoid and not any(k in m.category for k in skip)]
    return cands, kept


# ============ A1 节点 ============
class travel_agent_response(BaseModel):
    intent: Literal["new", "modify", "query", "preferences"] = Field(description="用户意图")
    target: Literal["all", "scenic", "meals", "route"] = Field(
        default="all",
        description="modify 时用户想改的部分：scenic=换景点，meals=换餐饮，"
                    "route=调整顺序/时间/交通/步行距离，all=整体改变；new 时填 all")
    changes: TripChanges = Field(description="本轮用户明确提到或修改的事实字段，未提到的留空")
    avoid: list[str] = Field(
        default_factory=list,
        description="用户明确不想要的地点，名称必须和「当前行程」里的一致")
    skip_categories: list[str] = Field(
        default_factory=list,
        description="用户已经完成或不需要的类别，只能取 午饭 / 茶歇 / 休息")
    reply: str = Field(
        description="给用户的回复。新规划或修改时，若必填信息（城市、日期、人数、预算）仍不全，"
                    "在这里追问缺少的项；信息齐全则简短确认")


A1_PROMPT = """
你是旅行管家agent，你的任务是根据用户需求，识别新规划、局部修改、只读追问和偏好管理。把自然语言转成约束并回答追问。
意图说明：new=新的旅行规划，或为新规划补充缺少的信息；modify=在已有行程（见「当前行程」）上的任何修改；
query=只读追问；preferences=偏好管理。
规则：
1. changes 只填用户本轮明确提到的事实字段（城市、日期、人数、预算、饮食、景点偏好、步行上限），
   没提到的一律留空，不要沿用「已确认信息」，也不要猜测。
2. modify 时用 target 说明用户想改哪一部分：scenic=换景点，meals=换餐饮，
   route=调整顺序、时间、交通或步行距离，all=整体改变（如换城市或日期）。new 时填 all。
   「已经吃完」「不用安排午饭」这类只是去掉某一类，target 填 route，用 skip_categories 表达，不要填 meals。
3. avoid：用户明确不想要的地点，名称必须和「当前行程」里的一致。
   例如「午饭换一家」时，target 填 meals，avoid 填当前行程里的午饭地点（是「当前行程」里的，不是以前换掉的）。
4. skip_categories：用户已经完成或不需要的类别，只能取「午饭」「茶歇」「休息」。例如「已经吃完了」填 ["午饭"]。
5. 金额统一为人均元数；用户说总预算且人数未知时，在 reply 中追问是否为人均。
6. 新规划或修改时，必填信息为城市、日期、人数、预算。把「已确认信息」和本轮输入合起来看，
   仍缺少的在 reply 中追问，每轮最多问两个问题；已齐全则简短确认。
交给主图的结果是：意图、变化字段、偏好与追问答复。
"""


def travel_agent(state: State):
    old_trip = state.get("trip") or {}
    known = "、".join(f"{k}={v}" for k, v in old_trip.items() if v not in (None, "", [])) or "无"
    stops = [s["name"] for s in (state.get("route") or {}).get("stops", [])]
    plan_text = " → ".join(stops) if stops else "暂无"

    agent = create_deep_agent(
        model=llm,
        tools=[],
        system_prompt=A1_PROMPT,
        skills=["./SKILLS/trip-brief"],
        backend=backend,
        response_format=ToolStrategy(travel_agent_response),  # 结构化输出
    )
    result = agent.invoke({"messages": [
        {"role": "user", "content": f"已确认信息：{known}\n当前行程：{plan_text}\n本轮输入：{state['query']}"}
    ]})
    resp = result["structured_response"]

    trip = update_trip(old_trip, resp.changes.model_dump(), resp.avoid, resp.skip_categories)
    prefs = Preferences(
        diet=trip.get("diet") or "",
        place=trip.get("place") or "",
        max_walk_distance=trip.get("max_walk_distance"),
        budget=trip.get("budget"),
    )
    redo = compute_redo(old_trip, trip, resp.target, resp.avoid,
                        state.get("candidates"), state.get("meals"), state.get("weather_info"),
                        skip=resp.skip_categories)
    meal_cats = meal_categories_to_redo(old_trip, trip, resp.target, resp.avoid, state.get("meals"))
    print(f">>> A1：intent={resp.intent}，target={resp.target}，avoid={resp.avoid}，"
          f"skip={resp.skip_categories}，需要重做={redo}，餐饮只重查类别={meal_cats or '全部'}")
    return {
        "intent": resp.intent,
        "trip": trip,
        "prefs": prefs,
        "reply": resp.reply.replace("\\n", "\n"),
        "redo": redo,
        "redo_meal_cats": meal_cats,
    }