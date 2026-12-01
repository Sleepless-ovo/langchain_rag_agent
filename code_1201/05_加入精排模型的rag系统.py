"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/1 15:41
@Desc    : 民法典 RAG 系统（混合召回 + RRF 融合 + bge-reranker 精排 + 多轮记忆 + 引用标注）
@Version : 1.2
"""

import os
import requests

from dotenv import load_dotenv
load_dotenv(override=True)

import jieba
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import SystemMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

# ========== 1. 模型与向量库 ==========
embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,
    timeout=30,
    max_retries=3,
)

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("AGNES_API_KEY"),
    base_url=os.getenv("AGNES_BASE_URL"),
    temperature=0.3,
    timeout=60,          # 单次调用超时
    max_retries=2,       # 失败重试
)

index = Chroma(
    persist_directory="vector_store/minfadian",
    embedding_function=embedding_model,
)

# ========== 2. 构建 BM25 检索器 ==========
data = index.get(include=["documents", "metadatas"])
all_texts = [t for t in data["documents"] if t and t.strip()]

all_documents = [
    Document(page_content=text, metadata=meta or {}, id=id_)
    for text, meta, id_ in zip(data["documents"], data["metadatas"], data["ids"])
    if text and text.strip()
]

if not all_documents:
    raise RuntimeError("向量库为空，请先建库：vector_store/minfadian")

stopwords = [
    "了", "的", "我", "你", "他", "她", "它", "这个", "那个", "请问",
    "吗", "？", "！", "(", ")", "[", "]", "{", "}", "#", "<", ">",
]

def jieba_process(text: str) -> list[str]:
    return [w for w in jieba.lcut(text) if w not in stopwords and len(w) > 1]

bm25retriever = BM25Retriever.from_documents(
    all_documents,
    preprocess_func=jieba_process,
)
bm25retriever.k = 10

similarityretriever = index.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10},
)

# ========== 3. RRF 融合 ==========
def reciprocal_rank_fusion(results: dict, k=10, top_n=4):
    doc_scores = {}
    doc_map = {}
    weights = {"vector": 0.5, "bm25": 0.5}

    for source, docs in results.items():
        w = weights.get(source, 0)
        for rank, doc in enumerate(docs, start=1):
            content = doc.page_content
            if content not in doc_map or (doc.metadata and not doc_map[content].metadata):
                doc_map[content] = doc
            doc_scores[content] = doc_scores.get(content, 0) + w * (1.0 / (k + rank))

    sorted_docs = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
    return [doc_map[c] for c in sorted_docs[:top_n]]

# ========== 4. 精排 ==========
LOW_CONFIDENCE_THRESHOLD = 0.3   # 最高精排分低于此值视为低置信度

def rerank_node(inputs: dict, top_n=3, score_threshold=0.1):
    query = inputs["query"]
    docs = inputs["docs"]
    if not docs:
        return []

    reranker_url = "https://api.siliconflow.cn/v1/rerank"
    api_key = os.getenv("BAAI_API_KEY")
    payload = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": query,
        "documents": [d.page_content for d in docs],
        "top_n": top_n,
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(reranker_url, json=payload, headers=headers, timeout=10)
        response.raise_for_status()
        result = response.json().get("results", [])

        rerank_docs = []
        for item in result:
            idx = item["index"]
            score = item["relevance_score"]
            doc = docs[idx]
            if score > score_threshold:
                doc.metadata["rerank_score"] = score
                rerank_docs.append(doc)
        return rerank_docs
    except Exception as e:
        print(f"[rerank 失败，降级为原始顺序] {e}")
        return docs[:top_n]

# ========== 5. 精排 retriever 链 ==========
final_retriever = (
    RunnableParallel(
        query=RunnablePassthrough(),
        docs=RunnableParallel(
            vector=similarityretriever,
            bm25=bm25retriever,
        )
        | RunnableLambda(reciprocal_rank_fusion),
    )
    | RunnableLambda(rerank_node)
)

# ========== 6. 提示词与记忆 ==========
store = {}

system_template = """
你是一个专业的法律助手，精通《中华人民共和国民法典》。

请严格根据下面提供的法律条文来回答用户的问题。
【重要规则】：
1. 如果用户的问题属于日常闲聊（打招呼，问日常问题等），请简短、幽默地回应，但不要长篇大论。如果与法律无关，请引导用户提问法律问题；或者直接回答：“抱歉，我是法律助手，只能回答与民法典相关的问题。您的提问与民法典无关。”
2. 如果提供的法律条文与问题完全无关，请回答：“民法典中未找到相关依据。”绝不要编造。但**如果条文部分相关，请结合法理进行解答，并在解答中说明部分法条可能不完全适用。**
3. 请不要试图在无关问题中强行解释法条。
4. 请用专业、客观的语气回答。
5. 引用法条时，必须在相应内容后标注条文编号，格式为「（《民法典》第X条）」，便于用户核对。
6. 如果上下文末尾出现【系统提示】说明检索相关度偏低，请务必在回答开头用一句话告知用户：
   “当前检索到的条文与您的问题相关度有限，以下分析仅供参考，建议补充具体情形以便更精准检索。”然后再按已有条文作答，不要因为置信度低就拒绝回答。
   
【检索到的相关法律条文】（每条已标注条文编号）：
{context}
"""

def get_session_history(session_id: str):
    """历史只存对话轮次，system 模板由 prompt 注入。"""
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# ========== 7. 问题改写 ==========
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

LEGAL_SHORT_WORDS = {
    "离婚", "继承", "遗嘱", "工伤", "合同", "侵权",
    "抵押", "质押", "赠与", "租赁", "抚养", "赡养",
    "监护", "代理", "时效", "违约", "定金", "彩礼",
}

def rewrite_question(input_dict):
    """
    返回 list[Document]：
      - 闲聊/极短非法律问题 → []
      - 法律问题 → 精排后的文档列表
    """
    history = input_dict.get("history", [])
    query = input_dict["query"].strip()

    if not query:
        return []

    if len(query) <= 2 and query not in LEGAL_SHORT_WORDS:
        print(f"=====短查询「{query}」非法律词，跳过检索=====")
        return []

    history_msgs = [m for m in history if not isinstance(m, SystemMessage)]
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    try:
        rewritten_query = rewrite_chain.invoke(
            {"history": history_msgs, "query": query}
        )
    except Exception as e:
        # 改写失败不阻塞，直接用原 query 检索
        print(f"[改写失败，使用原问题检索] {e}")
        rewritten_query = query

    if "NO_REWRITE" in rewritten_query.upper():
        print("=====命中闲聊/无需检索，跳过检索=====")
        return []

    print(f"=====改写后的问题如下=====\n{rewritten_query}")

    try:
        return final_retriever.invoke(rewritten_query)
    except Exception as e:
        print(f"[检索失败，返回空上下文] {e}")
        return []

# ========== 8. 上下文处理（带引用标注） ==========
def filter_and_trim_docs(docs):
    if not docs:
        return []
    return docs[:5]

def _format_doc_with_citation(doc, fallback_index):
    """给单条文档加上「【第X条】」前缀，优先用 metadata.article_id。"""
    article_id = doc.metadata.get("article_id", "")
    if not article_id:
        # 退化为序号
        article_id = f"片段{fallback_index}"
    return f"【{article_id}】{doc.page_content}"

def look_retrieved_content(docs):
    if not docs:
        print("=====未检索到相关条文=====")
        print("AI回答: ", end="")
        return "（未检索到相关条文）"

    # 取最高精排分作为置信度
    scores = [d.metadata.get("rerank_score", 0.0) for d in docs]
    max_score = max(scores) if scores else 0.0

    print("=====检索到的内容如下====")
    formatted = []
    for i, doc in enumerate(docs):
        text = _format_doc_with_citation(doc, i + 1)
        print(f"第{i + 1}条：{text}")
        formatted.append(text)

    context = "\n\n".join(formatted)

    # 低置信度提示
    if max_score < LOW_CONFIDENCE_THRESHOLD:
        print(f"=====低置信度：最高精排分 {max_score:.4f} < {LOW_CONFIDENCE_THRESHOLD}=====")
        context += (
            f"\n\n【系统提示】本次检索的最高相关度为 {max_score:.2f}（偏低），"
            "可能未覆盖用户问题的最佳条文。请在回答开头如实告知用户："
            "当前检索结果相关性有限，建议补充更多信息或说明具体情形，以便更精准检索；"
            "若已有条文与问题部分相关，可结合法理说明其局限性。"
        )

    print()
    print("AI回答: ", end="")
    return context

# ========== 9. RAG 链 ==========
prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{query}"),
])

rag_chain = (
    {
        "query": lambda x: x["query"],
        "history": lambda x: x.get("history", []),
        "context": (
            RunnableLambda(rewrite_question)
            | RunnableLambda(filter_and_trim_docs)
            | RunnableLambda(look_retrieved_content)
        ),
    }
    | prompt
    | llm
    | StrOutputParser()
)

rag_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="query",
    history_messages_key="history",
)

# ========== 10. 交互 ==========
if __name__ == "__main__":
    print("====民法典专家====")
    while True:
        try:
            input_text = input("请输入你的问题：")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if input_text.strip() == "退出":
            break
        if not input_text.strip():
            continue

        try:
            result = rag_with_history.stream(
                {"query": input_text},
                config={"configurable": {"session_id": "001"}},
            )
            for chunk in result:
                print(chunk, end="", flush=True)
            print()
        except Exception as e:
            print(f"\n[本轮处理出错] {e}\n")