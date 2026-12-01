"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/1 11:23
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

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
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnableLambda

# 向量相似度检索   稠密检索
# retriever=index.as_retriever(search_type="similarity",search_kwargs={"k":3})
data = index.get(include=['documents', 'metadatas'])
all_texts = [t for t in data['documents'] if t and t.strip()]

print("文档数:", len(all_texts))
print("空文档数:", sum(1 for t in all_texts if not t or not t.strip()))

tokenized = [jieba.lcut(t) for t in all_texts if t and t.strip()]
print("空 token 文档数:", sum(1 for tokens in tokenized if len(tokens) == 0))
print("平均 token 数:", sum(len(t) for t in tokenized) / max(len(tokenized), 1))
# print(all_texts)
all_documents = [
    Document(page_content=text, metadata=meta or {}, id=id_)
    for text, meta, id_ in zip(data['documents'], data['metadatas'], data['ids'])
    if text and text.strip()
]
stopwords = ["的","我","你","他","她","它","这个","那个","请问","吗","？","！","(",")","[","]","{","}","#","<",">"]
def jieba_process(text: str) -> list[str]:
    return [word for word in jieba.lcut(text) if word not in stopwords and len(word) > 1]

bm25retriever = BM25Retriever.from_documents(
    all_documents,
    preprocess_func=jieba_process,   # ← 正确的参数名
)

bm25retriever.k = 3  # 设置检索结果数量
similarityretriever = index.as_retriever(search_type="similarity",search_kwargs={"k":3})

# 融合排序
def reciprocal_rank_fusion(results: dict, k=10, top_n=4):
    print("===各路检索结果===")
    for source, docs in results.items():
        source_name = "向量检索" if source == "vector" else "BM25检索"
        print(f"{source_name}召回了{len(docs)}个文档")
        for i, doc in enumerate(docs):
            print(f"{source_name} 第{i+1}个文档: {doc.page_content}")

    doc_scores = {}
    doc_map = {}
    weights = {"vector": 0.5, "bm25": 0.5}

    for source, docs in results.items():
        w = weights.get(source, 0)
        for rank, doc in enumerate(docs, start=1):   # 从 1 开始
            content = doc.page_content
            # 只有当 content 还没记录，或新 doc 有 metadata 而旧 doc 没有时，才更新 doc_map
            if content not in doc_map or (doc.metadata and not doc_map[content].metadata):
                doc_map[content] = doc
            doc_scores[content] = doc_scores.get(content, 0) + w * (1.0 / (k + rank))

    print("===rrf分数===")
    print(f"doc_scores的大小为{len(doc_scores)}")
    print(doc_scores)

    sorted_docs = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
    return [doc_map[c] for c in sorted_docs[:top_n]]

final_retriever = (
    RunnableParallel(
        vector=similarityretriever,
        bm25=bm25retriever,
)
    | RunnableLambda(reciprocal_rank_fusion)  # 融合排序
)
# =================================================

# # 检索
# retriever = index.as_retriever(
#     search_type="similarity",
#     # search_type="mmr",#最大边际相关性  1 2 3
#     search_kwargs={"k": 3}
# )

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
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
    return final_retriever.invoke(rewritten_query)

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

    # 查看记忆
    print("=====记忆如下====")
    print(store["001"].messages)
