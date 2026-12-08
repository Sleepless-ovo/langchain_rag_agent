"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/8 15:46
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,END
from typing import TypedDict,Annotated,Sequence
import operator

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking": {"type": "disabled"}}
)

class State(TypedDict):
    task:str  # 当前任务
    researcher_result:str  # 研究员研究结果
    writer_result:str  # 主笔分析师写的内容
    reviewer_result:str  # 总编审校最终输出内容

    messages:Annotated[Sequence[str],operator.add]  # 添加说明信息

# 行业研究员
def researcherAgent(state:State):
    task = state.get("task","")
    prompt= f"""
        你是一名资深市场数据分析师，针对用户给定的行业话题，进行“地毯式”信息搜集，收集相关信息，数据，案例。
        行业话题：{task}
        输出内容：市场规模估算、核心技术痛点、头部竞争对手列表、未来发展趋势等未加工的硬核数据和事实材料
    """
    result = llm.invoke(prompt)
    print("========研究员研究结果========")
    print(result.content)

    return {
        "researcher_result":result.content,
        "messages":["研究员已完成研究工作"]
    }

# 主笔分析师
def writerAgent(state:State):
    task = state.get("task","")
    researcher_result = state.get("researcher_result","")
    prompt = f"""
            你是一名高级商业咨询顾问，根据用户给定的行业话题及接收研究员的研究结果，运用金字塔原理或 PEST 分析模型，将其转化为逻辑连贯、结构清晰的报告初稿。
            行业话题：{task}
            研究员的研究结果：{researcher_result}
            输出内容：包含引言、市场分析、竞品对比、结论与建议的结构化文章。
    """
    result = llm.invoke(prompt)
    print("========主笔分析师工作结果========")
    print(result.content)

    return {
        "writer_result": result.content,
        "messages": ["主笔分析师已完成写作工作"]
    }
# 总编审校
def reviewerAgent(state:State):
    task = state.get("task","")
    writer_result = state.get("writer_result","")
    prompt = f"""
        你是一名苛刻的主编 / 质检专家，根据用户给定的行业话题及主笔的初稿进行交叉比对。检查是否存在逻辑漏洞、AI 幻觉，并对排版格式（如 Markdown 标题、加粗）和用词专业度进行最终打磨。
        行业话题：{task}
        主笔分析师初稿：{writer_result}
        输出内容：可以直接交付给客户的最终定稿版报告。
    """
    result = llm.invoke(prompt)
    print("========总编审校工作结果========")
    print(result.content)

    return {
        "reviewer_result": result.content,
        "messages": ["总编审校已完成审校工作"]
    }

# 路由函数
def coordinator(state:State):
    if not (state.get("researcher_result") or "").strip():  # 如果共享状态中，researcher_result中有内容，说明研究工作已经完成；没有说明需要研究
        return "researcher"
    elif not (state.get("writer_result") or "").strip():
        return "writer"
    elif not (state.get("reviewer_result") or "").strip():
        return "reviewer"
    else:
        return "end"

graph = StateGraph(State)

# 添加节点
graph.add_node("researcherAgent",researcherAgent)
graph.add_node("writerAgent",writerAgent)
graph.add_node("reviewerAgent",reviewerAgent)

# 设置起点节点
graph.set_entry_point("researcherAgent")
# graph.add_edge("writerAgent","researcherAgent")
# 添加边
graph.add_conditional_edges("researcherAgent",
                            coordinator,  # 判断下一步去哪儿
                            {
                                "researcher":"researcherAgent",
                                "writer":"writerAgent",
                                "reviewer":"reviewerAgent",
                                "end":END
                            }
                            )
graph.add_conditional_edges("writerAgent",
                            coordinator,  # 判断下一步去哪儿
                            {
                                "researcher":"researcherAgent",
                                "writer":"writerAgent",
                                "reviewer":"reviewerAgent",
                                "end":END
                            }
                            )
graph.add_conditional_edges("reviewerAgent",
                            coordinator,  # 判断下一步去哪儿
                            {
                                "researcher":"researcherAgent",
                                "writer":"writerAgent",
                                "reviewer":"reviewerAgent",
                                "end":END
                            }
                            )

agent = graph.compile()  # 图编译
while True:
    input_text = input("请输入研究主题: ")
    if not input_text.strip():
        print("研究主题不能为空")
        continue
    if input_text == "退出":
        break
    result = agent.invoke({"task":input_text})
    print(result)





