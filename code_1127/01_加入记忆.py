"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/27 09:59
@Desc    : 
@Version : 1.0
"""

import warnings
# 屏蔽所有弃用警告
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
import pickle
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. 初始化
embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
)
vectorstore = Chroma(
    persist_directory='vector_store/minfadian',
    embedding_function=embedding_model,
    collection_name="minfadian"
)

import jieba
from langchain_classic.retrievers import EnsembleRetriever

# ================= 关键：先定义分词函数 =================
def chinese_tokenizer(text):
    # 使用结巴进行精确模式分词，并转为列表
    return list(jieba.cut(text))
# ========================================================

# 2. 修复 BM25 数据加载 (加入本地缓存机制)
print("正在加载本地数据建立 BM25 关键词索引...")

# 定义本地缓存文件路径
CACHE_FILE = "bm25_docs_cache.pkl"

if os.path.exists(CACHE_FILE):
    # 如果缓存文件存在，直接读取
    print("✅ 检测到本地缓存，正在快速加载...")
    with open(CACHE_FILE, "rb") as f:
        all_docs = pickle.load(f)
else:
    # 如果缓存不存在，从 Chroma 拉取并保存
    print("⏳ 首次运行，从向量库读取数据并生成缓存...")
    db_data = vectorstore.get()
    all_docs = []
    for content, meta in zip(db_data['documents'], db_data.get('metadatas', [{}] * len(db_data['documents']))):
        all_docs.append(Document(page_content=content, metadata=meta if meta else {}))

    # 保存到本地
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(all_docs, f)
    print("💾 缓存已保存至本地。")

# 3. 构建混合检索器
# 3.1 BM25 检索器 (加入中文分词)
bm25_retriever = BM25Retriever.from_documents(
    all_docs,
    preprocess_func=chinese_tokenizer # 这里引用就不会报错了
)
bm25_retriever.k = 5

# 3.2 向量检索器
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3.3 融合它们
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.6, 0.4]
)

# 4. 配置大模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("AGNES_API_KEY"),
    base_url=os.getenv("AGNES_BASE_URL"),
    temperature=0.1,
)

# 4.1 大模型意图分类器
def route_intent(question: str) -> str:
    """让大模型判断意图，只返回类别"""
    route_prompt = f"""
    你是一个意图分类器。请判断以下用户问题的意图：
    1. 如果是法律相关专业问题，输出：LEGAL
    2. 如果是日常闲聊、问聊天记录、问你是谁等，输出：CHAT
    3. 如果无法判断，输出：LEGAL

    用户问题：{question}
    只输出一个词，不要解释。
    """
    res = llm.invoke([("system", "你是一个意图分类器"), ("human", route_prompt)])
    return res.content.strip()

# 1. 记忆存储
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 2. 构建 Prompt（注意这里把 context 直接拼进 system 里）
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

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    MessagesPlaceholder(variable_name="history"),  # 历史记忆插在这里
    ("human", "{query}")                        # 用户的当前输入
])

# 3. LCEL 链
rag_chain = (
        {
            "query": lambda x: x["query"],
            # 关键修复：加这一行，让 history 从 config 中透传
            "history": lambda x: x.get("history", []),
            "context": (lambda x: x["query"]) | ensemble_retriever | (lambda docs: "\n".join(doc.page_content for doc in docs))
        }
        | prompt
        | llm
        | StrOutputParser()
)

# 4. 包装器
rag_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="query",
    history_messages_key="history"
)

# 5. 交互主循环
if __name__ == "__main__":
    print("====民法典专家====")
    while True:
        input_text = input("请输入你的问题：")
        if input_text == "退出":
            break

        result = rag_with_history.stream(
            input={"query": input_text},
            config={"configurable": {"session_id": "001"}}
        )

        for chunk in result:
            # 因为 StrOutputParser 返回的是字符串，所以直接判断空值即可，不能用 chunk.content
            if chunk:
                print(chunk, end="", flush=True)

        print()
