"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/9 09:23
@Desc    : 
@Version : 1.0
"""

from deepagents import create_deep_agent
from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from deepagents.backends import FilesystemBackend
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain.tools import tool

root_dir = Path(r"D:\ai2026\code\rag_langchain_code\code_1209")
root_dir.mkdir(exist_ok=True, parents=True)

# 提前建好需要的文件夹，防止底层写入报错
(root_dir / "reports").mkdir(exist_ok=True, parents=True)
(root_dir / "articles").mkdir(exist_ok=True, parents=True)
(root_dir / "code").mkdir(exist_ok=True, parents=True)
# 初始化文件系统后端
backend = FilesystemBackend(
    root_dir=str(root_dir),
    virtual_mode=True,
)

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    extra_body={"thinking": {"type": "disabled"}}
)

@tool
# 搜索工具
def search_web(query:str):
    """
    搜索工具：用于搜索相关信息
    :param query: 搜索关键字
    :return: 搜索结果
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(query,max_results=1)
    return response["results"][0]["content"]

# 子agent  研究员智能体
researcher_agent = {
    "name":"researcher_agent",
    "description":"行业研究员，擅长调研和信息整合",
    "system_prompt":"""
        你是专业的行业研究员，工作规范：
        1.使用search_web工具搜索相关信息
        2，将研究发展，整理成结构化的报告
        3.使用write_file工具将报告写入/reports目录下
        4，报告包括：背景、核心概念、应用场景、总结    
    """,
    "tools":[search_web],
    "model":llm
}

# 子agent  科技公关/技术布道师
writer_agent = {
    "name":"writer_agent",
    "description":"技术布道师，擅长将技术内容转化为通俗的文章 ",
    "system_prompt":"""
        你是专业的技术写手，工作规范：
        1.使用read_file工具读取/reports目录下的报告
        2，将复杂的概念，转换为通俗易懂的文章
        3.使用write_file工具将文章写入/articles目录下
    """,
    "tools":[],
    "model":llm
}

# 子agent  代码专家
codeExpert_agent = {
    "name":"codeExpert_agent",
    "description":"代码专家，擅长编写高质量的代码",
    "system_prompt":"""
        你是专业的代码专家，工作规范：
        1，编写清晰、注释完整的代码
        2.包含测试用例，验证完整性
        3.使用write_file工具将代码写入/code目录下
    """,
    "tools":[],
    "model":llm
}

# 主控agent
agent = create_deep_agent(
    model=llm,
    system_prompt="""
    你是一个企业级前沿技术一站式转化舱敏捷项目经理，接收到复杂任务后，首先调用内置的 `write_todos` 工具，将目标拆解为三个子任务。

    【工作原则】
    1、复杂任务，先用 write_todos 创建任务清单
    2、中间结果，写入文件系统 (write_file)
    3、需要深度调研时，委派给 researcher_agent
    4、需要撰写文档时，委派给 writer_agent
    5、需要编写代码时，委派给 codeExpert_agent
    """,
    subagents=[researcher_agent,writer_agent,codeExpert_agent],
    tools=[search_web],
    backend=backend
)

while True:
    user_input = input("请输入你的需求: ")
    if user_input == "退出":
        break
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    # 打印所有用到的工具，看看是不是真的调了 write_file
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"[工具调用] {tc['name']} -> 参数: {tc['args']}")
    # 打印最后一次对话内容
    print(result["messages"][-1].content)

    print("\n--- 检查本地产出 ---")
    for folder in ["reports", "articles", "code"]:
        folder_path = root_dir / folder
        if folder_path.exists() and os.listdir(folder_path):
            print(f"✅ {folder}/ 目录已生成 {len(os.listdir(folder_path))} 个文件")