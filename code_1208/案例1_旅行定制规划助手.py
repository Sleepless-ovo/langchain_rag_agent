"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 19:33
@Desc    : 
@Version : 1.0
"""

"""
旅行定制规划助手 - LangGraph 多智能体模板
"""

import os
from typing import Annotated,Sequence,TypedDict
import operator
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langgraph.graph import END,StateGraph

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking":{"type":"disabled"}}
)

class TravelState(TypedDict):
    user_input:str          # 用户原始需求
    requirement:str         # 1.需求分析员产出
    itinerary:str           # 2.行程规划师产出
    booking_options:str     # 3.预定比价员产出
    booking_time:str        # 4.预算核算员产出
    final_plan:str          # 5.方案校验员最终输出

    messages:Annotated[Sequence[str],operator.add]  # 添加说明信息


def requirement_agent(state: TravelState):
    prompt = f"""
        你是一名旅行需求分析员，请从用户输入中结构化提炼：
        目的地、天数、预算、出行人数、偏好标签（以及未明确项的合理假设）。
        用户输入：{state.get("user_input", "")}
    """
    result = llm.invoke(prompt)
    return {
        "requirement": result.content,
        "messages": ["需求分析员已完成需求提炼"],
        }

def itinerary_agent(state: TravelState):
    prompt = f"""
        你是一名资深行程规划师，请根据以下需求按天生成景点路线与时间安排，注意避开闭馆日与交通绕路冲突：
        需求信息：{state.get("requirement", "")}
    """
    result = llm.invoke(prompt)
    return {
        "itinerary": result.content,
        "messages": ["行程规划师已完成行程安排"],
    }

def booking_agent(state: TravelState):
    prompt = f"""
        你是一名旅行预订比价员，请结合需求与行程，给出机票/大交通与酒店的比价对比及高性价比推荐选项：
        需求信息：{state.get("requirement", "")}
        行程安排：{state.get("itinerary", "")}
    """
    result = llm.invoke(prompt)
    return {
        "booking_options": result.content,
        "messages": ["预订比价员已完成比价推荐"],
    }

def budget_agent(state: TravelState):
    prompt = f"""
        你是一名旅行预算核算员，请汇总交通、住宿、餐饮、门票/购物等费用，生成总预算、结余/超支情况及优化建议：
        需求信息：{state.get("requirement", "")}
        行程安排：{state.get("itinerary", "")}
        比价方案：{state.get("booking_options", "")}
    """
    result = llm.invoke(prompt)
    return {
        "budget_summary": result.content,
        "messages": ["预算核算员已完成预算核算"],
    }


def reviewer_agent(state: TravelState):
    prompt = f"""
        你是一名旅行方案校验员，请核查行程合理性、交通/住宿比价与预算一致性。
        如发现时间冲突、超支或细节矛盾，请直接在输出中修正并说明原因，最终给出可直接交付的完整方案：
        原始需求：{state.get("user_input", "")}
        需求拆解：{state.get("requirement", "")}
        行程安排：{state.get("itinerary", "")}
        比价方案：{state.get("booking_options", "")}
        预算核算：{state.get("budget_summary", "")}
    """
    result = llm.invoke(prompt)
    return {
        "final_plan": result.content,
        "messages": ["方案校验员已完成校验与定稿"],
    }

# 初始化
graph = StateGraph(TravelState)

# 为agent注册节点
graph.add_node("requirementAgent", requirement_agent)
graph.add_node("itineraryAgent", itinerary_agent)
graph.add_node("bookingAgent", booking_agent)
graph.add_node("budgetAgent", budget_agent)
graph.add_node("reviewerAgent", reviewer_agent)

# 单向流水线：直接用 add_edge 顺序串联
graph.set_entry_point("requirementAgent")
graph.add_edge("requirementAgent", "itineraryAgent")
graph.add_edge("itineraryAgent", "bookingAgent")
graph.add_edge("bookingAgent", "budgetAgent")
graph.add_edge("budgetAgent", "reviewerAgent")
graph.add_edge("reviewerAgent", END)

travel_agent = graph.compile()

if __name__ == "__main__":
    while True:
        user_query = input("\n请输入您的旅行需求: ").strip()
        if not user_query:
            print("需求不能为空")
            continue
        if user_query == "退出":
            break
        result = travel_agent.invoke({"user_input": user_query})
        print("\n========== 最终方案 ==========")
        print(result["final_plan"])
        print("执行轨迹:", result["messages"])

