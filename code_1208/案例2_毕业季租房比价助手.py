"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 19:34
@Desc    : 
@Version : 1.0
"""

"""
毕业季租房比价助手 - LangGraph 多智能体模板
"""

import os
from typing import Annotated, Sequence, TypedDict
import operator
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv(override=True)

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking": {"type": "disabled"}},
)

class RentalState(TypedDict):
    user_input: str      # 用户原话
    requirement: str     # 1.需求分析员
    candidates: str      # 2.房源检索员
    budget: str          # 3.预算核算员
    final_plan: str      # 4.方案校验员

    messages: Annotated[Sequence[str], operator.add]

def requirement_agent(state: RentalState):
    prompt = f"""
        你是一名租房需求分析员，请从用户原话中提炼：
        目标区域、月租上限、地铁步行分钟上限、必需设施、加分偏好。
        用户原话：{state.get("user_input", "")}
    """
    result = llm.invoke(prompt)
    return {
        "requirement": result.content,
        "messages": ["需求分析员已完成需求提炼"],
    }

def finder_agent(state: RentalState):
    prompt = f"""
        你是一名房源检索员，请根据用户的硬性条件生成几组贴合场景的候选房源信息（含小区/户型/面积/朝向/楼层/月租/水电物业宽带/地铁通勤距离/租赁性质与设施情况）：
        需求条件：{state.get("requirement", "")}
    """
    result = llm.invoke(prompt)
    return {
        "candidates": result.content,
        "messages": ["房源检索员已输出候选房源"],
    }

def budget_agent(state: RentalState):
    prompt = f"""
        你是一名租房预算核算员，请针对候选房源计算每月总成本（租金+水电燃气+物业+宽带等）与首次入住一次性成本，并对比预算上限给出结余/超支分析：
        需求条件：{state.get("requirement", "")}
        候选房源：{state.get("candidates", "")}
    """
    result = llm.invoke(prompt)
    return {
        "budget": result.content,
        "messages": ["预算核算员已完成成本核算"],
    }

def verifier_agent(state: RentalState):
    prompt = f"""
        你是一名租房方案校验员，请对照预算上限、地铁通勤时间、必需设施（如燃气灶、洗衣机、水电性质等）逐一校验候选房源：
        不符合硬性条件的房源直接剔除并写明原因，保留合规房源并给出推荐排序与最终签约核验方案：
        用户原话：{state.get("user_input", "")}
        需求条件：{state.get("requirement", "")}
        候选房源：{state.get("candidates", "")}
        成本核算：{state.get("budget", "")}
    """
    result = llm.invoke(prompt)
    return {
        "final_plan": result.content,
        "messages": ["方案校验员已完成核验并输出最终方案"],
    }

graph = StateGraph(RentalState)

graph.add_node("requirementAgent", requirement_agent)
graph.add_node("finderAgent", finder_agent)
graph.add_node("budgetAgent", budget_agent)
graph.add_node("verifierAgent", verifier_agent)

# 四个节点顺序连线，无条件边、无返修循环
graph.set_entry_point("requirementAgent")
graph.add_edge("requirementAgent", "finderAgent")
graph.add_edge("finderAgent", "budgetAgent")
graph.add_edge("budgetAgent", "verifierAgent")
graph.add_edge("verifierAgent", END)

rental_agent = graph.compile()

if __name__ == "__main__":
    while True:
        user_query = input("\n请输入租房需求（输入“退出”结束）: ").strip()
        if not user_query:
            print("需求不能为空")
            continue
        if user_query == "退出":
            break
        result = rental_agent.invoke({"user_input": user_query})
        print("\n========== 租房比价与核验方案 ==========")
        print(result["final_plan"])
        print("执行轨迹:", result["messages"])