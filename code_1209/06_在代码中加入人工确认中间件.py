"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/9 16:53
@Desc    : 
@Version : 1.0
"""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from tavily import TavilyClient
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command
#智能搜索智能体
#1、搜索工具
@tool
def search(query:str) -> str:
    """
    联网搜索功能
    :param query:
    :return: 搜索结果
    """
    try :
        tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = tavily_client.search(query, max_results=1)

        return f"搜索结果：{response['results'][0]['content']}"
    except Exception as e :
        return f"搜索失败：错误信息为：{str(e)}"
@tool
def calculate(expression:str) -> str:  #123+213423-2343*2432/(3243-12313)
    '''
    计算功能
    :param expression: 数学表达式
    :return: 计算结果
    '''
    try :
        allowed=set("0123456789+*/-().")
        if not all (c in allowed for c in expression) :
            return "输入的表达式包含无效字符"
        result=eval(expression)
        return f"计算结果：{result}"
    except Exception as e :
        return f"计算失败：错误信息为：{str(e)}"
@tool
def write_file(file_name:str,content:str) -> str:
    """
    写入文件功能
    :param file_name: 文件名
    :param content: 内容
    :return: 文件写入成功信息
    """
    try :
        base_dir=os.path.abspath(os.getcwd())
        target=os.path.realpath(os.path.join(base_dir,file_name))
        if os.path.dirname(target) != base_dir :
            return f"文件 {file_name} 写入失败：仅允许写入当前目录"
        with open(target,"w",encoding="utf-8") as fp :
            fp.write(content)
            return f"文件 {file_name} 写入成功"
    except Exception as e :
        return f"文件 {file_name} 写入失败：错误信息为：{str(e)}"

# 计算下面式子3242-234-234-234/234*3242，并将结果保存out.txt中
class ReActAgent:

    def __init__(self):
        self.llm=ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
        )
        self.tools=[search,calculate,write_file]
        self.memory=MemorySaver()
        # 人机交互中间件
        human_in_the_loop=HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file":True  #当调用write_file工具时，打断模型，等待用户确认
            }
        )
        self.agent=create_agent(
            model = self.llm,
            tools=self.tools,
            checkpointer=self.memory,
            system_prompt="你是一个专业的AI助手，请合理使用工具，一步一步完成用户的任务，不要编造信息。",
            middleware=[human_in_the_loop],  #添加人机交互中间件
        )
    def run(self,query:str,thread_id:str="默认会话"):
        from langchain_core.messages import HumanMessage

        messages=[HumanMessage(content=query)]
        current_input={"messages":messages}
        printed_ids=set()  # 已打印过的消息id，避免恢复流时重复输出
        try :
            while True:
                result=self.agent.stream(  #流式输出
                    current_input,
                    config={"configurable":{"thread_id":thread_id}},
                    stream_mode="values",  #流式输出
                )
                # 添加一个中断状态检测
                last_state = None
                for res in result:
                    last_state = res
                    for mes in res.get("messages",[]):
                        mid=getattr(mes,"id",None) or f"obj-{id(mes)}"
                        if mid in printed_ids :
                            continue
                        printed_ids.add(mid)
                        # 只打印新的AI消息，跳过工具消息与用户消息
                        if getattr(mes,"type","") == "ai" and getattr(mes,"content","") :
                            print(mes.content,end="",flush=True)
                print()

                if last_state and isinstance(last_state,dict) and last_state.get("__interrupt__"): #判断是否被中断
                    interrupts=last_state["__interrupt__"]
                    payload=getattr(interrupts[0],"value",interrupts[0])
                    action_requests=payload.get("action_requests",[]) if isinstance(payload,dict) else []
                    print("需要用户确认写入文件操作")
                    decisions=[]
                    for req in action_requests:
                        desc=req.get("description") or req.get("name")
                        print(f"待确认操作：{desc}，入参：{req.get('args')}")
                        user_confirm=input("是否确认该操作？(是/否):")
                        if user_confirm == "是":  #批准，请继续
                            decisions.append({"type":"approve"})
                        else:  #拒绝，并把拒绝结果回传给模型
                            decisions.append({"type":"reject","message":"用户拒绝该操作"})
                    # 决策数量必须与挂起的工具调用数量一致
                    current_input=Command(resume={"decisions":decisions})
                else:
                    break  #没有被中断，直接退出
        except Exception as e :
            print(f"\n[运行异常] {type(e).__name__}: {e}")
# 计算3-234*243+234*23,并保存到result.txt中
if __name__ == '__main__':
    agent=ReActAgent()
    while True:
        query=input("请输入你的问题:")
        if query=="退出":
            break
        agent.run(query)






