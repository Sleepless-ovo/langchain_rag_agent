"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 16:32
@Desc    :
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
import pickle
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.messages import HumanMessage, AIMessage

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

# 5. 构建 Prompt (注意：这里去掉了 {question})
system_template = """
你是一个专业的法律助手，精通《中华人民共和国民法典》。

请严格根据下面提供的法律条文来回答用户的问题。
【重要规则】：
1. 如果用户的问题属于日常闲聊，请简短、幽默地回应，但不要长篇大论。如果与法律无关，请引导用户提问法律问题；或者直接回答：“抱歉，我是法律助手，只能回答与民法典相关的问题。您的提问与民法典无关。”
2. 如果提供的法律条文与问题无关，请回答：“民法典中未找到相关依据。”绝不要编造。
3. 请不要试图在无关问题中强行解释法条。
4. 请用专业、客观的语气回答。

【检索到的相关法律条文】：
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    MessagesPlaceholder(variable_name="history"),  # 历史记忆插在这里
    ("human", "{question}")                        # 用户的当前输入
])

# 6. 组装链 (修改了变量名避免冲突)
def format_docs_for_llm(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
        {"context": ensemble_retriever | format_docs_for_llm, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
)

# 初始化摘要记忆（需要传入模型，因为要用模型来生成摘要）
memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=2000,  # 设定一个阈值，超过这个token数就会触发摘要
    return_messages=True  # 关键！返回消息对象，而不是拼接好的字符串
)

# 7. 测试 (交互式循环)
if __name__ == "__main__":
    print("=" * 50)
    print("📚 欢迎使用《民法典》AI 法律助手 (带记忆版) 📚")
    print("输入您的问题，AI 会为您查阅相关法条。")
    print("输入 '退出' 或 'quit' 即可结束对话。")
    print("=" * 50)

    while True:
        try:
            question = input("\n👤 您的问题：").strip()
        except KeyboardInterrupt:
            print("\n\n👋 感谢使用，再见！")
            break

        if question.lower() in ['退出', 'quit', 'exit']:
            print("👋 感谢使用，再见！")
            break

        if not question:
            continue

        try:
            intent = route_intent(question)

            if intent == "CHAT":
                print("思考中...")
                print("\n🤖 AI 回答：", end="")
                full_answer = ""

                # 获取历史（此时 memory 里只有之前的记录，没有当前问题，完美）
                chat_messages = [("system", "你是一个友好的助手，能记住用户提供的所有信息。")] + \
                                memory.load_memory_variables({})["history"] + \
                                [("human", question)]

                for chunk in llm.stream(chat_messages):
                    if chunk.content:
                        print(chunk.content, end="", flush=True)
                        full_answer += chunk.content
                print("\n")

                # 成功回答后，再存进 memory
                if full_answer:
                    memory.chat_memory.add_user_message(question)
                    memory.chat_memory.add_ai_message(full_answer)
                continue

            else:
                print("【调试】正在检索法条...")
                docs = ensemble_retriever.invoke(question)
                print(f"【调试】检索到了 {len(docs)} 条法条，准备发给大模型...")

                context = "\n\n".join(doc.page_content for doc in docs)

                # 组装 Prompt（同样，先拼历史+当前问题，再去请求大模型）
                messages = [("system", system_template.format(context=context))]
                messages += memory.load_memory_variables({})["history"]
                messages.append(("human", question))

                print("\n🤖 AI 回答：", end="")
                full_answer = ""

                for chunk in llm.stream(messages):
                    if chunk.content:
                        print(chunk.content, end="", flush=True)
                        full_answer += chunk.content

                print("\n")

                # 成功回答后，再存进 memory
                if full_answer:
                    memory.chat_memory.add_user_message(question)
                    memory.chat_memory.add_ai_message(full_answer)

        except Exception as e:
            if "429" in str(e):
                print("\n⏳ 哎呀，请求太频繁了，服务器限流了。请等 10 秒钟再问吧～")
            else:
                print(f"\n❌ 发生错误：{e}")
                print("请检查网络或 API 配置后重试。")
            print("-" * 50)
            continue