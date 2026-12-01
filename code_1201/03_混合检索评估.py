"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/1 11:30
@Desc    : 
@Version : 1.0
"""

import warnings
warnings.filterwarnings("ignore", message=r"Importing .* from 'ragas\.metrics' is deprecated",
                        category=DeprecationWarning)
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import re
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.run_config import RunConfig
from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    ResponseRelevancy,
    AnswerCorrectness
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma


eval_llm = ChatOpenAI(
    model=os.getenv("EVAL_MODEL_NAME"),
    api_key=os.getenv("EVAL_API_KEY"),
    base_url=os.getenv("EVAL_BASE_URL"),
    extra_body={"enable_thinking": False}
)
eval_embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)

MAX_WORKERS = 4

SYSTEM_PROMPT = """
    你是一个专业的民法典专家。
    你的任务是：严格根据【检索内容】来回答用户的问题。
    【绝对规则】：
    1. 如果【检索内容】中包含了相关法律依据，请基于这些依据作答，并尽量引用法条。
    2. 如果【检索内容】中完全没有相关法律依据，请直接回答：“根据现有检索内容无法确定”，绝对不要利用你自身的参数知识去编造答案。
"""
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
# rag系统提示词
rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT + "检索内容: {contexts}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}\n请直接输出答案："),
    ]
)

index = Chroma(
    persist_directory="vector_store/minfadian",
    embedding_function=eval_embedding_model,
)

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

# rag系统使用的大模型
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    max_retries=3,
    request_timeout=30,
)


# 构建一个记忆
def build_history_msgs(raw_history):
    msgs = []
    # 将原始评估数据集中的记忆，转换为langchain的消息格式
    for history in raw_history:
        if history["role"] == "human":
            msgs.append(HumanMessage(content=history["content"]))
        else:
            msgs.append(AIMessage(content=history["content"]))
    return msgs


def run_rag_chain(question, raw_history):
    history_msgs = build_history_msgs(raw_history)

    # 无论是单轮还是多轮，都强制让大模型改写/提取关键词
    rewritten_query = (
        (rewrite_prompt | llm | StrOutputParser()).invoke({"query": question, "history": history_msgs})
    )
    # 拼接原始问题和改写后的问题，进行检索
    search_query = f"{question}\n{rewritten_query}"
    # 检索上下文
    docs = final_retriever.invoke(search_query)
    # 将检索到的上下文，拼接为一个字符串
    context = "\n".join([doc.page_content for doc in docs])
    # 调用rag系统，生成答案
    answer = (rag_prompt | llm | StrOutputParser()).invoke(
        {"query": rewritten_query, "contexts": context, "history": history_msgs}
    )
    return rewritten_query, answer, docs


def extract_doc_id(doc) -> str:
    meta = doc.metadata or {}
    source = meta.get("条", "") or doc.page_content
    m = re.search(r"^(第[零一二三四五六七八九十百千]+条)", source)
    return m.group(1) if m else ""


# rag系统
def collect_rag_outputs(item):
    question = item["question"]
    ground_truth = item["ground_truth_answer"]
    target_id = item["article_id"]
    raw_history = item["history"] or []

    rewritten_query, answer, docs = run_rag_chain(question, raw_history)

    # 获取检索docs中的id
    retrieved_ids = [extract_doc_id(doc) for doc in docs]
    # 数据集中的法律条款  在检索结果中是否出现
    hit = 1 if target_id and target_id in retrieved_ids else 0

    # 平均倒数排名
    # mrr （mean reciprocal rank）

    rank = (retrieved_ids.index(target_id) + 1) if hit else 0
    mrr = 1.0 / rank if rank > 0 else 0.0

    return {
        "id": item["id"],
        "type": item.get("type", "single"),
        "target_article_id": target_id,
        "retrieved_docs_ids": retrieved_ids,
        "question": question,
        "rewritten_query": rewritten_query,
        "answer": answer,
        "ground_truth_answer": ground_truth,
        "contexts": [doc.page_content for doc in docs],
        "hit": hit,
        "mrr": mrr,
    }


def main():
    # 1、读取评估数据集
    with open("data/eval_dataset3.jsonl", "r", encoding="utf-8") as fp:
        items = []
        for line in fp:
            items.append(json.loads(line))

    # for item in items:
    #     print(item)

    # 2、加载rag系统生成答案和检索得到的上下文
    print("加载rag系统生成答案和检索得到的上下文")
    records = []
    # 进程池，并发执行
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        furtures = [pool.submit(collect_rag_outputs, item) for item in items]  # 获取reg的输出
        for fur in as_completed(furtures):
            records.append(fur.result())
    # 按id排序
    records.sort(key=lambda x: x["id"])
    # ---- 新增排查打印 ----
    print("\n" + "=" * 20 + " 检索结果排查 " + "=" * 20)
    for r in records:
        print(f"问题: {r['question'][:20]}...")
        print(f"改写后的问题: {r['rewritten_query']}")
        print(f"目标法条: {r['target_article_id']}")
        print(f"检索到的法条: {r['retrieved_docs_ids']}")
        print(f"是否命中 (hit): {r['hit']}, 倒数排名 (MRR): {r['mrr']:.2f}")
        print("-" * 50)
    print("=" * 58 + "\n")
    # ------------------------
    metrics = [
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
        AnswerCorrectness(),
    ]
    # 配置运行参数
    run_config = RunConfig(max_workers=MAX_WORKERS, timeout=120, max_retries=3)
    # 将rag系统生成的答案和检索得到的上下文，转换为ragas的样本格式
    samples = [
        SingleTurnSample(
            user_input=item["question"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["ground_truth_answer"]
        ) for item in records
    ]
    # 将rag系统的回答，组装成一个ragas的评估集格式
    eval_datasaet = EvaluationDataset(samples=samples)
    evaluator_llm = LangchainLLMWrapper(eval_llm)
    evaluator_embedding_model = LangchainEmbeddingsWrapper(eval_embedding_model)
    # 3、再使用ragas进行评估
    ragas_results = evaluate(
        dataset=eval_datasaet,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embedding_model,
        run_config=run_config
    )
    print(ragas_results)


if __name__ == '__main__':
    main()
