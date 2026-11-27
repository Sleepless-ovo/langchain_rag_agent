"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/27 11:06
@Desc    : 
@Version : 1.0
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("AGNES_API_KEY"),
    base_url=os.getenv("AGNES_BASE_URL"),
)

index = Chroma(
    persist_directory='vector_store/minfadian',
    embedding_function=embedding_model,
    collection_name="minfadian"
)
print("向量总数：", index._collection.count())
# 查看数据库中的内容
# result=index.get(include=['embeddings',"documents"])
# print(result)

# 检索
retriever = index.as_retriever(
    search_type="similarity",
    # search_type="mmr",#最大边际相关性  1 2 3
    search_kwargs={"k": 3}
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import SystemMessage

store = {}

system_template = """
你是一个专业的法律助手，精通《中华人民共和国民法典》。

请严格根据下面提供的法律条文来回答用户的问题。
【重要规则】：
1. 如果用户的问题属于日常闲聊（打招呼，问日常问题等），请简短、幽默地回应，但不要长篇大论。如果与法律无关，请引导用户提问法律问题；或者直接回答：“抱歉，我是法律助手，只能回答与民法典相关的问题。您的提问与民法典无关。”
2. 如果提供的法律条文与问题无关，请回答：“民法典中未找到相关依据。”绝不要编造。
3. 请不要试图在无关问题中强行解释法条。
4. 请用专业、客观的语气回答。

【检索到的相关法律条文】：
{context}
"""

# 获取记忆
def get_session_history(session_id: str):
    if session_id not in store:  # 如果会话的记忆不存在
        history = InMemoryChatMessageHistory()
        # 添加系统提示词
        history.add_message(SystemMessage(system_template))
        store[session_id] = history

    return store[session_id]

# 查看改写后的问题
def look_rewrited_query(rewrited_query):
    print("=====改写后的问题如下====")
    print(rewrited_query)
    return rewrited_query
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    你是一个严谨的查询改写器。
    你的任务是：结合历史记录，把用户最新的问题改写为一个独立的、完整的、适合去法律知识库检索的句子。
    
    【绝对规则】：
    1. 只输出改写后的句子，不要输出任何解释、分析、格式或前缀！
    2. 如果用户的问题属于闲聊（如打招呼，询问日常/简单问题等），请直接输出原话，不要做任何改写。
    3. 不要把历史对话中的答案直接写进检索词里，只需补全代词（如把“他”改成具体人名）。
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "用户最新的问题：{query}\n请直接输出改写后的检索词："),
])

# 问题改写(通过大模型进行问题改下)
def rewrite_question(input_dict):
    history=input_dict["history"]
    # if not history:  # 如果记忆为空，不进行改写  直接输出原始问题
    #     return look_rewrited_query(input_dict["query"])
    if len(history) == 1:  # 第一个问题时记忆中只有系统提示词，直接输出原始问题
        return look_rewrited_query(input_dict["query"])

    # 进行改写
    rewrite_chain=rewrite_prompt | llm | StrOutputParser() | RunnableLambda(look_rewrited_query)

    return rewrite_chain.invoke(input_dict)
#将问题改写函数 封装成一个链
rewrite_chain=RunnableLambda(rewrite_question)

# 提示词中包括
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_template),
        MessagesPlaceholder(variable_name="history"),  # 加入记忆的内容
        ("human", "{query}"),
    ]
)

# 查看检索内容,并将检索到的内容拼接成一个字符串
def look_retrieved_content(docs):
    print("=====检索到的内容如下====")
    for i, doc in enumerate(docs):
        print(f"第{i + 1}条检索结果为：{doc.page_content}")
    print()
    print("AI回答: ", end="")

    return "\n".join(doc.page_content for doc in docs)

# 在链条中加入  history
rag_chain = (
        {
            "query": lambda x: x["query"],
            "history": lambda x: x.get("history", []), # 兼容写法
            "context": rewrite_chain | retriever | RunnableLambda(look_retrieved_content)
            # 将检索到的内容，拼接成一个字符串  (检索到的上下文)
        }
        | prompt  # 增强
        | llm
        | StrOutputParser()  # 将大模型的得到的内容，解析成字符串
)
# 带记忆的rag
rag_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="query",  # 问题
    history_messages_key="history"  # 记忆
)

print("====民法典专家====")
while True:
    input_text = input("请输入你的问题：")
    if input_text == "退出":
        break
    result = rag_with_history.stream({  # 会自动的将记忆加入
        "query": input_text,
    },
        config={"configurable": {"session_id": "001"}}
    )
    for chunk in result:
        print(chunk, end="", flush=True)
    print()

    # 查看记忆
    print("=====记忆如下====")
    print(store["001"].messages)



# 高空抛物砸坏了我的车，该怎么处理？
# 如果没有找到责任主体该怎么处理？
