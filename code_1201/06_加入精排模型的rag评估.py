"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/2
@Desc    : RAG 评估 + 精排模型（RRF 之后接 BAAI/bge-reranker-v2-m3）
          合并了 06 课堂版（RAGAS 主链路）与 04 精排版（rerank_node）。
          记录 RRF 之后 / 精排之后 两个阶段的 Hit 与 MRR，便于 A/B 看精排收益。
@Version : 2.0
"""

import warnings
warnings.filterwarnings("ignore", message=r"Importing .* from 'ragas\.metrics' is deprecated",
                        category=DeprecationWarning)
import os
import re
import json
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv(override=True)

import jieba
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.run_config import RunConfig
from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    ResponseRelevancy,
    AnswerCorrectness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# =====================================================================
#  0. 参数配置（按表「版本差异对比」，沿用 03/04 你的口径）
# =====================================================================
MAX_WORKERS = 4

# 召回规模：向量 / BM25 各 3 条，RRF 取 4，精排取 2（你的版本）
VECTOR_K = 3
BM25_K = 3
RRF_TOP_N = 4
RERANK_TOP_N = 2
RERANK_SCORE_THRESHOLD = 0.1
RRF_K = 10          # 你的版本用 10（课堂版 06 是 60，对比项见 xlsx）

# =====================================================================
#  1. 模型配置
# =====================================================================
# RAG 生成用的大模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    max_retries=3,          # 06 的优势：配了重试
    request_timeout=30,     # 06 的优势：配了超时
)

# RAGAS 评估用的 LLM / Embedding（注意：评估模型与生成模型是两套 key/url）
eval_llm = ChatOpenAI(
    model=os.getenv("EVAL_MODEL_NAME"),
    api_key=os.getenv("EVAL_API_KEY"),
    base_url=os.getenv("EVAL_BASE_URL"),
    extra_body={"enable_thinking": False},
)
eval_embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本不做长度校验
)

# =====================================================================
#  2. Prompt
# =====================================================================
SYSTEM_PROMPT = """
    你是一个专业的民法典专家。
    你的任务是：严格根据【检索内容】来回答用户的问题。
    【绝对规则】：
    1. 如果【检索内容】中包含了相关法律依据，请基于这些依据作答，并尽量引用法条。
    2. 如果【检索内容】中完全没有相关法律依据，请直接回答：“根据现有检索内容无法确定”，绝对不要利用你自身的参数知识去编造答案。
"""

# 查询改写器：把口语化 / 多轮问题改写为独立的法律检索句
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    你是一个严谨的查询改写器。
    你的任务是：结合历史记录，把用户最新的问题改写为一个独立的、完整的、适合去法律知识库检索的句子。
    如果是多轮对话或口语化问题，请结合历史，将用户问题改写为包含完整上下文的法律检索句子。请尽量保留问题中特有的专有名词或动作（如：审批手续、生效条件），不要泛化为具体的合同类型。
    如果你要检索具体的法条，请在改写时保留具体法条的描述，例如‘办理审批手续’、‘业主公共通道’、‘出租人维修义务’等，不要只写宽泛的词。

    【绝对规则】：
    1. 只输出改写后的句子，不要输出任何解释、分析、格式或前缀！
    2. 如果用户的问题属于闲聊（如打招呼，询问日常/简单问题等），请直接输出原话，不要做任何改写。
    3. 不要把历史对话中的答案直接写进检索词里，只需补全代词（如把“他”改成具体人名）。
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "用户最新的问题：{query}\n请直接输出改写后的检索词："),
])

# RAG 生成用提示词（严格版：无依据就答“无法确定”）
rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT + "检索内容: {contexts}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}\n请直接输出答案："),
    ]
)

# =====================================================================
#  3. 检索链路：向量 + BM25 -> RRF -> 精排
#     输入沿用「字符串」写法（你的 03/04），不走课堂版 06 的字典写法
# =====================================================================
index = Chroma(
    persist_directory="vector_store/minfadian",
    embedding_function=eval_embedding_model,
)

# 向量相似度检索（稠密检索）
similarityretriever = index.as_retriever(search_type="similarity", search_kwargs={"k": VECTOR_K})

# BM25 稀疏检索：jieba 分词 + 中文停用词过滤（你 01 版的优化）
data = index.get(include=['documents', 'metadatas'])
all_texts = [t for t in data['documents'] if t and t.strip()]
all_documents = [
    Document(page_content=text, metadata=meta or {}, id=id_)
    for text, meta, id_ in zip(data['documents'], data['metadatas'], data['ids'])
    if text and text.strip()
]

stopwords = ["的", "我", "你", "他", "她", "它", "这个", "那个", "请问", "吗", "？", "！",
            "(", ")", "[", "]", "{", "}", "#", "<", ">"]

def jieba_process(text: str) -> list:
    """jieba 分词 + 去掉停用词 + 去掉单字（保留有实义的词元）。"""
    return [w for w in jieba.lcut(text) if w not in stopwords and len(w) > 1]

bm25retriever = BM25Retriever.from_documents(
    all_documents,
    preprocess_func=jieba_process,   # ← 正确的参数名
)
bm25retriever.k = BM25_K


def reciprocal_rank_fusion(results: dict, k=RRF_K, top_n=RRF_TOP_N):
    """RRF 融合：rank 从 1 开始，处理 doc_map 的 metadata 覆盖问题（你 06 的优势点）。"""
    for source, docs in results.items():
        source_name = "向量检索" if source == "vector" else "BM25检索"
        # 调试信息已按需保留，生产可注释
        pass

    doc_scores = {}
    doc_map = {}
    weights = {"vector": 0.5, "bm25": 0.5}

    for source, docs in results.items():
        w = weights.get(source, 0)
        for rank, doc in enumerate(docs, start=1):   # 从 1 开始（06 的优势）
            content = doc.page_content
            # 只有 content 还没记录，或新 doc 有 metadata 而旧 doc 没有时，才更新 doc_map
            if content not in doc_map or (doc.metadata and not doc_map[content].metadata):
                doc_map[content] = doc
            doc_scores[content] = doc_scores.get(content, 0) + w * (1.0 / (k + rank))

    sorted_docs = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
    return [doc_map[c] for c in sorted_docs[:top_n]]


# ---------- 精排节点（从你的 04 合并进来）----------
def rerank_node(inputs: dict, top_n=RERANK_TOP_N, score_threshold=RERANK_SCORE_THRESHOLD,
                max_retries=3, backoff=1.5):
    """
    调 SiliconFlow 的 bge-reranker-v2-m3 做精排。

    【注意事项 2】精排返回空列表兜底：召回只有 3+3 条、精排只取 2 条，
    阈值 0.1 过滤后很容易为空。空 contexts 会让几个 RAGAS 指标失真，
    严格提示词又直接答“无法确定”。所以空结果就回退到「精排前的候选 docs」。
    【注意事项 3】精排接口没有容错：raise_for_status 遇限流会中断线程池，
    这里加 try/except + 指数退避重试；重试仍失败则降级用原候选。
    【注意事项 4】rerank 的 query 是拼接后的 search_query（原问题 + 改写句），
    是否合适需要看效果（见 xlsx 版本差异）。
    【注意事项 5】用 BAAI_API_KEY 调 SiliconFlow 接口，请确认它和该接口匹配。
    """
    query = inputs["query"]
    docs = inputs["docs"]            # 这里 docs 是 RRF 融合后的候选
    if not docs:
        return []

    reranker_url = "https://api.siliconflow.cn/v1/rerank"
    api_key = os.getenv("BAAI_API_KEY")   # 注意事项 5：需确认 key 与 SiliconFlow 匹配
    payload = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": query,                 # 注意事项 4：拼接后的 search_query
        "documents": [d.page_content for d in docs],
        "top_n": top_n,
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = None
    for attempt in range(max_retries):
        try:
            response = requests.post(reranker_url, json=payload, headers=headers, timeout=10)
            response.raise_for_status()
            break
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"[精排接口失败，降级为 RRF 原始候选] {e}")
                return docs            # 兜底：返回精排前的候选，保证不空
            time.sleep(backoff ** attempt)   # 指数退避

    result = response.json().get("results", [])

    rerank_docs = []
    for item in result:
        idx = item["index"]
        score = item["relevance_score"]
        doc = docs[idx]
        if score > score_threshold:
            doc = doc.model_copy() if hasattr(doc, "model_copy") else doc
            doc.metadata = dict(doc.metadata or {})
            doc.metadata["rerank_score"] = score
            rerank_docs.append(doc)

    # 注意事项 2：阈值过滤后可能为空 → 回退到精排前的候选（取前 top_n 条），避免 contexts 空
    if not rerank_docs:
        return docs[:top_n]
    return rerank_docs


# 检索链路：向量 + BM25 并行 -> RRF 融合 -> 精排
# 输入是「字符串」（你的写法），内部拆成 vector / bm25 两路
final_retriever = (
    RunnableParallel(
        vector=similarityretriever,
        bm25=bm25retriever,
    )
    | RunnableLambda(reciprocal_rank_fusion)   # RRF 融合
)

# 精排检索链路：RRF 之后接精排
rerank_retriever = (
    RunnableParallel(
        query=lambda s: s,                        # 透传 search_query
        docs=RunnableParallel(vector=similarityretriever, bm25=bm25retriever)
              | RunnableLambda(reciprocal_rank_fusion),
    )
    | RunnableLambda(rerank_node)
)

# =====================================================================
#  4. RAG 链路：改写 -> 检索(精排) -> 生成
# =====================================================================
def build_history_msgs(raw_history):
    """将原始评估数据集中的记忆转换为 langchain 消息格式（history 里不放 SystemMessage，06 优势）。"""
    msgs = []
    for history in raw_history:
        if history["role"] == "human":
            msgs.append(HumanMessage(content=history["content"]))
        else:
            msgs.append(AIMessage(content=history["content"]))
    return msgs


def run_rag_chain(question, raw_history):
    history_msgs = build_history_msgs(raw_history)

    # 无论单轮多轮，都强制让大模型改写 / 提取关键词（你的 03/04 口径：总是改写）
    rewritten_query = (
        (rewrite_prompt | llm | StrOutputParser()).invoke({"query": question, "history": history_msgs})
    )
    # 拼接原始问题和改写后的问题，进行检索（你的版本：检索用“原问题+改写句”）
    search_query = f"{question}\n{rewritten_query}"

    # RRF 融合后的候选（精排前）
    rrf_docs = final_retriever.invoke(search_query)
    # 精排后的结果（带空结果兜底）
    docs = rerank_retriever.invoke(search_query)

    context = "\n".join([doc.page_content for doc in docs])
    answer = (rag_prompt | llm | StrOutputParser()).invoke(
        {"query": rewritten_query, "contexts": context, "history": history_msgs}
    )
    return rewritten_query, answer, docs, rrf_docs


def extract_doc_id(doc) -> str:
    meta = doc.metadata or {}
    source = meta.get("条", "") or doc.page_content
    m = re.search(r"^(第[零一二三四五六七八九十百千]+条)", source)
    return m.group(1) if m else ""


def _hit_mrr(retrieved_ids: list, target_id: str):
    """根据检索到的法条 id 列表，计算 Hit 与 MRR（口径：按法条 id 命中）。"""
    hit = 1 if target_id and target_id in retrieved_ids else 0
    rank = (retrieved_ids.index(target_id) + 1) if hit else 0
    mrr = 1.0 / rank if rank > 0 else 0.0
    return hit, mrr


def collect_rag_outputs(item):
    question = item["question"]
    ground_truth = item["ground_truth_answer"]
    target_id = item["article_id"]
    raw_history = item["history"] or []

    rewritten_query, answer, docs, rrf_docs = run_rag_chain(question, raw_history)

    # 注意事项 7：分别记录 RRF 之后 与 精排之后 两个阶段的 Hit / MRR，做 A/B 对比
    rrf_ids = [extract_doc_id(d) for d in rrf_docs]
    rerank_ids = [extract_doc_id(d) for d in docs]

    rrf_hit, rrf_mrr = _hit_mrr(rrf_ids, target_id)
    rerank_hit, rerank_mrr = _hit_mrr(rerank_ids, target_id)

    return {
        "id": item["id"],
        "type": item.get("type", "single"),
        "target_article_id": target_id,
        "rrf_retrieved_ids": rrf_ids,
        "retrieved_docs_ids": rerank_ids,          # 最终进入生成的是精排后结果
        "question": question,
        "rewritten_query": rewritten_query,
        "answer": answer,
        "ground_truth_answer": ground_truth,
        "contexts": [doc.page_content for doc in docs],   # 精排后（带兜底），保证非空
        # RRF 之后
        "rrf_hit": rrf_hit,
        "rrf_mrr": rrf_mrr,
        # 精排之后
        "hit": rerank_hit,
        "mrr": rerank_mrr,
    }


# =====================================================================
#  5. 主流程
# =====================================================================
def main():
    # 1. 读取评估数据集
    with open("data/eval_dataset3.jsonl", "r", encoding="utf-8") as fp:
        items = [json.loads(line) for line in fp if line.strip()]

    # 2. 加载 RAG 系统生成答案与检索上下文（线程池并发）
    print("加载 rag 系统生成答案和检索得到的上下文")
    records = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(collect_rag_outputs, item) for item in items]
        for fut in as_completed(futures):
            records.append(fut.result())
    records.sort(key=lambda x: x["id"])

    # ---- 两阶段命中排查输出（RRF 之后 vs 精排之后）----
    print("\n" + "=" * 20 + " 检索结果排查（两阶段对比）" + "=" * 20)
    for r in records:
        print(f"问题: {r['question'][:20]}...")
        print(f"改写后的问题: {r['rewritten_query']}")
        print(f"目标法条: {r['target_article_id']}")
        print(f"  RRF 后  检索到的法条: {r['rrf_retrieved_ids']}  hit={r['rrf_hit']} mrr={r['rrf_mrr']:.2f}")
        print(f"  精排后 检索到的法条: {r['retrieved_docs_ids']}  hit={r['hit']} mrr={r['mrr']:.2f}")
        print("-" * 50)
    print("=" * 58 + "\n")

    # 3. RAGAS 评估（user_input 用原始问题，你的 03/04 口径）
    metrics = [
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
        AnswerCorrectness(),
    ]
    run_config = RunConfig(max_workers=MAX_WORKERS, timeout=120, max_retries=3)

    samples = [
        SingleTurnSample(
            user_input=item["question"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["ground_truth_answer"],
        ) for item in records
    ]
    eval_dataset = EvaluationDataset(samples=samples)
    evaluator_llm = LangchainLLMWrapper(eval_llm)
    evaluator_embedding_model = LangchainEmbeddingsWrapper(eval_embedding_model)

    ragas_results = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embedding_model,
        run_config=run_config,
    )
    print("=== RAGAS 结果 ===")
    print(ragas_results)


if __name__ == '__main__':
    main()

