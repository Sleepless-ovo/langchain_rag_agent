"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/9 14:04
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from autogen_agentchat.teams import RoundRobinGroupChat,SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console
from autogen_agentchat.agents import AssistantAgent,CodeExecutorAgent
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_ext.models.openai import OpenAIChatCompletionClient

llm = OpenAIChatCompletionClient(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    model_info={
        "vision":False,
        "function_calling":True,
        "json_output":True,
        "family":"unknown"
    }
)

planner = AssistantAgent(
    name="planner",
    model_client=llm,
    tools=[],
    system_message="""
        你是一个任务规划智能体，接收用户输入，分析需求，将任务拆解为具体的编程步骤。
    """
)

engineer = AssistantAgent(
    name="engineer",
    model_client=llm,
    tools=[],
    system_message="""
        你是一个任务工程师智能体，根据规划智能体的规划内容，编写具体的 Python 脚本；根据评论家智能体的反馈，修改代码并重新执行。
    """
)

executor = CodeExecutorAgent(
    name="executor",
    code_executor=LocalCommandLineCodeExecutor(work_dir="./executor",cleanup_temp_files=True),
    description="执行python代码，返回执行结果。"
)

critic = AssistantAgent(
    name="critic",
    model_client=llm,
    tools=[],
    system_message="""
    你是一个任务评论家智能体，检查上一步executor的执行结果，判断是否出错：
    1.如果出错，告诉engineer进行修改代码，并重新执行。
    2.如果没有出错，返回 "TERMINATE"
    """
)

text_termination = TextMentionTermination("TERMINATE")
# team = RoundRobinGroupChat(
#     [planner,engineer,executor,critic],  # 智能体轮流发言
#     termination_condition=text_termination,
#     max_turns=20
# )

team = SelectorGroupChat(
    [planner,engineer,executor,critic],
    termination_condition=text_termination,
    max_turns=20,
    model_client=llm,   # 通过大模型选择下一个智能体
)

async def main():
    task = input("请输入任务: ")
    await Console(team.run_stream(task=task))  # 异步 打印实时输出结果

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())

