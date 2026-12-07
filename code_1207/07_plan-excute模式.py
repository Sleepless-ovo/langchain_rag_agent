"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 16:25
@Desc    : 
@Version : 1.0
"""

# 规划-->执行 模式(给一个主题，生成一份报告)
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langgraph.graph import StateGraph,END
from typing import TypedDict,List
from langchain_openai import ChatOpenAI


# 配置模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking_config":{"type": "disabled"}},
)

class State(TypedDict):
    query: str  # 报告主题
    plan_list: List[str]  # 规划列表
    executed_list: List[str]  # 已执行列表
    result: str  # 报告内容

# 规划节点
def plan(state:State):
    """
    规划节点：根据用户输入的主题，生成规划列表
    :param state: 状态字典，包含用户输出的主题
    :return: 更新后的状态
    """
    plan_prompt = f"""
    你是规划节点，根据研报主题，将任务分解成具体的执行步骤：
    研报主题：{state["query"]}
    要求：
        1.每个步骤都可以执行，请以1、2、3...等数字编号。
        2.步骤之间要有逻辑顺序。
        3.用简洁的语言描述每个步骤。
    
    请以列表形式返回规划列表。
    """
    response = llm.invoke(plan_prompt)

    response_list = []
    for res in response.content.split("\n"):
        if res:
            response_list.append(res)
    state["plan_list"] = response_list
    print(state["plan_list"])
    return state

# 执行节点
def execute(state:State):
    """
    执行节点：根据规划列表，执行每个步骤
    :param state: 状态字典，包含规划列表
    :return: 更新后的状态
    """
    executed_list = state.get("executed_list",[])
    if len(state["plan_list"]) > len(executed_list):
        current_step = state["plan_list"][len(executed_list)]

        plan_prompt = f"""
        你是执行节点，根据研报主题及规划列表，执行每个步骤：
        研报主题：{state["query"]}
        规划列表：{state["plan_list"]}
        已执行列表：{executed_list}
        当前执行步骤：{current_step}
        
        请执行当前步骤。
        """
        response = llm.invoke(plan_prompt)
        print(response.content)
        executed_list.append(current_step)
        state["executed_list"] = executed_list

        return state
    else:
        state["result"] = "所有步骤执行完成"
        return state

# 判断是否继续执行
def should_continue(state:State)->bool:
    if len(state["plan_list"]) > len(state["executed_list"]):
        return "continue"
    else:
        return "end"

# 创建状态图
graph = StateGraph(State)
# 添加节点
graph.add_node("plan",plan)
graph.add_node("execute",execute)
# 添加边
graph.set_entry_point("plan")
graph.add_edge("plan","execute")

graph.add_conditional_edges("execute",
                            should_continue,
                            {
                                "end":END,
                                "continue":"execute",
                            })
agent = graph.compile() # 编译状态图，生成智能体

while True:
    user_input = input("请输入研报的主题：")
    if user_input == "退出":
        break
    result = agent.invoke(
        {"query":user_input}
    )
    print(result)













