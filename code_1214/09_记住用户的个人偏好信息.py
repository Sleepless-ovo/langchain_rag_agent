"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 17:20
@Desc    : 
@Version : 1.0
"""

#可输入   记住  姓名=张三   查看记忆  忘记记忆
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import dynamic_prompt,ModelRequest
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

llm=ChatOpenAI(
            model=os.getenv("MODEL_NAME"),
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            # extra_body={"thinking":{"type":"disabled"}}  #关闭模型思考
        )
long_memory=InMemoryStore()
short_memory=InMemorySaver()

@dynamic_prompt
def dynamic_prompt_get_long_memory(request: ModelRequest) -> str:
    store = request.runtime.store
    namespaces = store.list_namespaces()
    all_items = []                       # ← 先初始化，保证循环不执行也有值
    for ns in namespaces:
        items = store.search(ns, limit=3)
        # print(ns, items)
        all_items.extend(items)

    # 将记忆内容整理成可读文本
    memory_text = "\n".join(
        f"{item.key}: {item.value.get('value')}" for item in all_items
    ) or "（暂无长期记忆）"

    return (
        "你是一个全能助手，结合当前用户资料和长期记忆，回答用户的问题。\n"
        f"长期记忆：\n{memory_text}"
    )

agent=create_agent(
    model=llm,
    tools=[],
    system_prompt="你是一个全能的助手，可以回答用户的问题",
    checkpointer=short_memory,  # 短期记忆
    store=long_memory,  # 长期记忆
    middleware=[dynamic_prompt_get_long_memory],  # 动态提示中间件

)
namespace=("users","user_001","profile")
keys_list=[]
while True:
    input_text=input("请输入你的问题:").strip()

    if input_text=="退出":
        break
    if not input_text:
        continue
    if "=" not in input_text:
        print("格式应为：记住 键=值")
        continue
    if input_text.startswith(("记住","请记住")):
        #获取 长期记忆的key和value
        key,value = input_text.removeprefix("请").removeprefix("记住").strip().split("=", 1)
        keys_list.append(key)  # 记录key
        # 存储长期记忆
        long_memory.put(
            namespace,
            key,
            {
                "value":value
            }
        )
        print("记住成功")
    elif input_text.startswith("查看记忆"):
        for key in keys_list:
            item = long_memory.get(namespace, key)
            if item:
                print(f"{key}: {item.value['value']}")
    else:
        result=agent.invoke(
            {"messages":[{"role":"user","content":input_text}]},
            config={"configurable":{"thread_id":"1"}}
        )
        print(result["messages"][-1].content)

        print("----------------")
        print("agent长期记忆:")
        namespaces=agent.store.list_namespaces()
        for ns in namespaces:
            items=agent.store.search(ns,limit=3)
            print(ns,items)

