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

# ================= 插入混合检索代码 =================
import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

# 1. 定义中文分词器
def chinese_tokenizer(text):
    return list(jieba.cut(text))

# 2. 从 Chroma 中把所有文档拉出来，准备做 BM25
# 注意：这里直接拉取了所有数据，如果你电脑慢，等个几秒
db_data = index.get()
all_docs = [Document(page_content=content, metadata=meta if meta else {})
            for content, meta in zip(db_data['documents'], db_data.get('metadatas', [{}] * len(db_data['documents'])))]

# 3. 构建 BM25 检索器
bm25_retriever = BM25Retriever.from_documents(all_docs, preprocess_func=chinese_tokenizer)
bm25_retriever.k = 10

# 4. 构建向量检索器
vector_retriever = index.as_retriever(search_kwargs={"k": 10})

# 5. 融合它们
retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)
# =================================================

# # 检索
# retriever = index.as_retriever(
#     search_type="similarity",
#     # search_type="mmr",#最大边际相关性  1 2 3
#     search_kwargs={"k": 3}
# )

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
2. 如果提供的法律条文与问题完全无关，请回答：“民法典中未找到相关依据。”绝不要编造。但**如果条文部分相关，请结合法理进行解答，并在解答中说明部分法条可能不完全适用。**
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
    你的任务是：结合历史记录，把用户最新的问题改写为一个独立、完整、适合去法律知识库检索的句子。

    【最高指令（必须无条件遵守）】：
    1. 只输出改写后的句子，绝对不要输出任何解释、分析、格式或前缀！
    2. 如果用户的问题属于**【日常打招呼、询问你是谁、询问过去聊了什么、纯粹的感谢或再见】**，请只输出四个字母：NO_REWRITE。
    3. 如果用户问的是**任何法律问题**（哪怕它看起来非常完整清晰），请**绝对不要**输出 NO_REWRITE，而是直接输出原话或者补全后的检索句。
    4. 不要把历史对话中的答案直接写进检索词里，只需补全代词（如把“他”改成具体人名）。
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "用户最新的问题：{query}\n请直接输出改写后的检索词（或 NO_REWRITE）："),
])

def rewrite_question(input_dict):
    history = input_dict["history"]
    query = input_dict["query"]

    # 如果历史记录里只有系统提示词，或者问题极短（比如就两个字），直接跳过改写
    if len(history) == 1 or len(query) <= 2:
        # 直接返回一个空的 Document 列表作为 context，绕过检索
        # 这样 Prompt 里的 context 会被填充为空，大模型根据系统提示自己应对闲聊
        return []

        # 进行改写
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()
    rewritten_query = rewrite_chain.invoke(input_dict)

    # 如果改写结果告诉咱们“不需要检索”
    if "NO_REWRITE" in rewritten_query.upper():
        print(f"=====命中闲聊/无需检索，原话输出=====")
        # 同样返回空文档列表，不查库
        return []

    print(f"=====改写后的问题如下=====\n{rewritten_query}")
    # 正常走检索
    return retriever.invoke(rewritten_query)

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

# 写一个精准过滤函数
def filter_and_trim_docs(docs):
    if not docs:
        return []
    # 因为混合检索没分数，直接硬截断前 5 条，通常也够用了
    # 如果你非要用分数，可以修改 vector_retriever 的 as_retriever 为 return_source_documents=True
    return docs[:5]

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
            "context": (
                RunnableLambda(rewrite_question)
                | RunnableLambda(filter_and_trim_docs)
                | RunnableLambda(look_retrieved_content)
            )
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

    # # 查看记忆
    # print("=====记忆如下====")
    # print(store["001"].messages)



# 高空抛物砸坏了我的车，该怎么处理？
# 如果没有找到责任主体该怎么处理？
