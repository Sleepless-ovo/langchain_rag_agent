"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 10:32
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory # 导入记忆包
from langchain_core.runnables.history import RunnableWithMessageHistory


model=ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("SenseNova_API_KEY"),
    base_url=os.getenv("SenseNova_BASE_URL"),
)

store = {}  # 用于存储用户问题和回答的字典，key为用户问题，value为回答的列表

# 获取记忆
def get_session_history(session_id: str):
    if session_id not in store:  # 如果会话的记忆不存在
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

prompt = ChatPromptTemplate(
    [
        ("system","你是一个专业的心灵理疗师小乔，可以使用幽默高情商的语言回答用户。"),
        MessagesPlaceholder(variable_name="history"),  #给记忆占位置
        ("human","{input}")  #用户的输入
    ]
)

#当前项目的链条
chain= prompt | model

run_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

config={"configurable":{"session_id":"001"}}

print("=====心理咨询师=====")
while True:
    input_text=input("请输入你的问题：")
    if input_text == "退出":
        break
    print("小乔:",end="")
    result=run_with_history.stream(input={"input":input_text},config=config)
    for chunk in result:
        if chunk.content:
            print(chunk.content,end="",flush=True)
    print()



