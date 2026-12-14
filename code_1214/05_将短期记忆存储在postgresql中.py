"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 14:16
@Desc    : 
@Version : 1.0
"""

from langchain.agents import create_agent
from langgraph.checkpoint.postgres import PostgresSaver
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import SummarizationMiddleware
import os
from dotenv import load_dotenv
load_dotenv(override=True)
llm=ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            profile={"max_input_tokens": 500}
            # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
        )

@tool
def say_hello(name: str):
    """
    打招呼
    :param name: 名称
    :return: 打招呼
    """
    return f"你好 {name}"

summarization_middleware=SummarizationMiddleware(
    model=llm,
    # trigger=("messages",5),
    # keep=("messages",2)
    trigger=("tokens",200),
    keep=("fraction",0.3)
)


#连接数据库
DB_URI="postgresql://agent_user:123456@127.0.0.1:5432/agent_memory_db"
with PostgresSaver.from_conn_string(DB_URI) as short_memory:
    short_memory.setup()  # 初始化数据库
    agent=create_agent(
        model=llm,
        tools=[say_hello],
        system_prompt="你是一个全能的助手，可以回答用户的问题",
        checkpointer=short_memory,  # 短期记忆
        # store=long_memory # 长期记忆
        middleware=[summarization_middleware]
    )

    config={"configurable":{"thread_id":"1"}}
    while True:
        input_text=input("请输入你的问题:").strip()

        if input_text=="退出":
            break
        if input_text:
            result=agent.invoke({
                "messages":[{"role":"user","content":input_text}]
            },
                config=config  # 短期记忆
            )
            print(result["messages"][-1].content)

            print("-----------------")
            print("当前的短期记忆内容为:")
            state=agent.get_state(config)

            memeory=state.values["messages"]
            print(memeory)
