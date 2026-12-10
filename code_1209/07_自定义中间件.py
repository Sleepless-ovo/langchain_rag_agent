"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 09:27
@Desc    : 
@Version : 1.0
"""

#通过装饰器来实现自定义中间件
from langchain.agents.middleware import (before_agent,before_model,wrap_model_call,after_model,wrap_tool_call,after_agent)
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
import time
load_dotenv(override=True)

@before_agent
def log_agent(request,state,*args,**kwargs):
    print("\n开始执行agent")
    # print("agent当前的状态:",state)
    # print("agent当前的请求:",request)

    return state

@before_model
def load_request(request,state,*args,**kwargs):
    print("\n开始执行模型")
    # print("agent当前的状态:",state)
    # print("agent当前的请求",request)
    return state

@wrap_tool_call
def timer_warp_tool(request,handler,*args,**kwargs):
    print("\n开始调用工具")
    start_time=time.time()
    result=handler(request)
    end_time=time.time()
    print(f"工具调用耗时：{end_time-start_time}秒")

    return result

@tool
def get_weather_for_location(city:str)->str:
    """
    根据城市名称查询天气信息。
    :param city: 城市名称
    :return: 天气信息
    """
    return f"{city}的天气是很好，阳光明媚"

llm=ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
)

agent=create_agent(
    model=llm,
    tools=[get_weather_for_location],
    system_prompt="你是天气查询助手，如果用户需要查询天气，可以使用get_weather_for_location工具来查询天气信息；其他问题，直接回答用户。",
    middleware=[log_agent,load_request,timer_warp_tool],
)

while True:
    input_text=input("请输入你的问题：").strip()
    if input_text == "退出":
        break
    if input_text: # 确保输入内容不为空
        result=agent.stream({"messages":[{"role":"user","content":input_text}]},stream_mode="values")
        for chunk in result:
            print(chunk["messages"][-1].content,end="",flush=True)
            # print(chunk["model"]["messages"][0].content,end="",flush=True)
        print("\n")
    else:
        print("请输入有效的问题")









