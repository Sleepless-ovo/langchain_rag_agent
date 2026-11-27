"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 10:14
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

model = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("SenseNova_API_KEY"),
    base_url=os.getenv("SenseNova_BASE_URL"),
)
print("====心灵理疗师====")

# 对话记忆列表
chat_history = []
chat_history.append(SystemMessage("你是一个专业的心灵理疗师小乔，可以使用幽默高情商的语言回答用户。"))

while True:
    input_text = input("请输入你的问题: ").strip()
    if not input_text:
        continue
    if input_text == "退出":
        break
    chat_history.append(HumanMessage(input_text))  # 将用户问题添加到对话记忆列表
    print("小乔: ", end="")
    result = model.stream(chat_history)
    ai_answer = ""  # 用于拼接ai回答
    for chunk in result:
        if chunk.content:
            print(chunk.content, end="", flush=True)
            ai_answer += chunk.content  # 将流式输出的文本累加到ai_answer中

    print()

    chat_history.append(AIMessage(ai_answer))  # 将ai回答添加到记忆列表





