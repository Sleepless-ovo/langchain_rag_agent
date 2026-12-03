"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/3 14:36
@Desc    : 三路混合检索（可切换云端 SiliconFlow / 本地 Ollama 向量库）
@Version : 1.1

三路混合检索：向量 + BM25 + 知识图谱，RRF 融合 + reranker 精排。

默认使用方案二的云端库：
    persist_dir = vector_store/yiliao_siliconflow_bge_m3
    collection  = medical_bge_m3_siliconflow
    embedding   = SiliconFlow BAAI/bge-m3

切回本地 Ollama 库：
    python 05_三路混合检索.py --embed-provider ollama

.env 可配置：
    VECTOR_STORE_DIR     向量库目录（默认按 provider 选云端/本地目录）
    VECTOR_COLLECTION    集合名（默认按 provider 选云端/本地集合）
    EMBED_PROVIDER       siliconflow / ollama（默认 siliconflow）
    EMBED_MODEL          云端模型名，默认 BAAI/bge-m3
    SILICON_API_KEY / BAAI_API_KEY      云端 Key
    SILICON_BASE_URL / BAAI_BASE_URL    云端地址
    OLLAMA_EMBED_MODEL   本地模型名，默认 bge-m3:latest
    OLLAMA_BASE_URL / OLLAMA_HOST       本地地址，默认 http://localhost:11434

注意：查询侧 embedding 必须与入库侧一致；云端库不要用 Ollama 查询，反之亦然。
"""

import argparse
import os

import jieba
import py2neo
import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableWithMessageHistory,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv(override=True)

# 默认路径：云端（方案二）与本地（原 04 脚本）两套取值
CLOUD_PERSIST_DIR = "vector_store/yiliao_siliconflow_bge_m3"
CLOUD_COLLECTION = "medical_bge_m3_siliconflow"
LOCAL_PERSIST_DIR = "vector_store/yiliao_bge_m3"
LOCAL_COLLECTION = "medical_bge_m3"

# 运行时初始化，避免 --help 时连接向量库/Neo4j
embedding_model = None
llm = None
index = None
graph = None
bm25retriever = None
similarityretriever = None

store = {}


def parse_args():
    parser = argparse.ArgumentParser(
        description="三路混合检索（可切换云端 SiliconFlow / 本地 Ollama 向量库）"
    )
    parser.add_argument(
        "--persist-dir", default=None,
        help="向量库目录；默认取 VECTOR_STORE_DIR，否则按 provider 选择",
    )
    parser.add_argument(
        "--collection", default=None,
        help="Chroma 集合名；默认取 VECTOR_COLLECTION，否则按 provider 选择",
    )
    parser.add_argument(
        "--embed-provider", default=os.getenv("EMBED_PROVIDER", "siliconflow"),
        choices=["siliconflow", "ollama", "local"],
        help="embedding 提供方：siliconflow（云端）或 ollama/local（本地），默认 siliconflow",
    )
    parser.add_argument(
        "--embed-model", default=None,
        help="覆盖 embedding 模型名；不填则按 provider 读取环境变量",
    )
    args = parser.parse_args()

    provider = args.embed_provider.lower()
    if args.persist_dir is None:
        args.persist_dir = os.getenv("VECTOR_STORE_DIR") or (
            CLOUD_PERSIST_DIR if provider == "siliconflow" else LOCAL_PERSIST_DIR
        )
    if args.collection is None:
        args.collection = os.getenv("VECTOR_COLLECTION") or (
            CLOUD_COLLECTION if provider == "siliconflow" else LOCAL_COLLECTION
        )
    return args


def build_embedding_model(args):
    """查询侧 embedding 必须与入库侧一致"""
    provider = args.embed_provider.lower()
    if provider == "siliconflow":
        api_key = os.getenv("SILICON_API_KEY") or os.getenv("BAAI_API_KEY")
        base_url = (
            os.getenv("SILICON_BASE_URL")
            or os.getenv("BAAI_BASE_URL")
            or "https://api.siliconflow.cn/v1"
        )
        model = args.embed_model or os.getenv("EMBED_MODEL") or "BAAI/bge-m3"
        if not api_key:
            raise SystemExit(
                "缺少云端 API Key：请在 .env 设置 SILICON_API_KEY 或 BAAI_API_KEY"
            )
        return OpenAIEmbeddings(
            model=model,
            api_key=api_key,
            base_url=base_url,
            chunk_size=10,
            check_embedding_ctx_length=False,
        )

    if provider in ("ollama", "local"):
        from langchain_ollama import OllamaEmbeddings

        model = args.embed_model or os.getenv("OLLAMA_EMBED_MODEL") or "bge-m3:latest"
        base_url = (
            os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or "http://localhost:11434"
        )
        return OllamaEmbeddings(
            model=model,
            base_url=base_url,
            client_kwargs={"timeout": 120},
        )

    raise SystemExit(f"不支持的 embedding provider: {provider}")


def get_all_documents(vector_store, batch_size=500):
    """分页获取 Chroma 中的所有文档，避免 too many SQL variables"""
    all_documents = []
    offset = 0
    while True:
        batch = vector_store.get(
            include=["documents", "metadatas"],
            limit=batch_size,
            offset=offset,
        )
        if not batch["documents"]:
            break
        for text, meta in zip(batch["documents"], batch["metadatas"]):
            all_documents.append(Document(page_content=text, metadata=meta or {}))
        offset += len(batch["documents"])
    return all_documents


stopwords = ["他们", "她们", "它们", "，", "。", "！", "？", "（", "）", "【", "】",
             "《", "》", "请问", "这个", "那个"]


def jieba_process(text: str):
    return [word for word in jieba.lcut(text) if word not in stopwords and len(word) > 1]


def retrieve_from_graph(question):
    """从 Neo4j 知识图谱做 1 跳 / 2 跳检索"""
    keywords = extract_medical_keywords(question)
    graph_context = []
    for word in keywords:
        cql01 = f"""
        match (h)-[r]->(t)
        where type(r) in {GRAPH_RELATION_TYPES}
          and (h:疾病 or t:疾病)
          and (h.name = $word or t.name = $word or h.name contains $word or t.name contains $word)
        return labels(h)[0] as head_type,h.name as head_name,type(r) as relation,labels(t)[0] as tail_type,t.name as tail_name
        order by case when h.name = $word or t.name = $word then 0 else 1 end
        limit {GRAPH_CYPHER_LIMIT}
        """
        results = graph.run(cql01, parameters={"word": word})
        if results:
            for res in results:
                head = res["head_name"]
                tail = res["tail_name"]
                relation = res["relation"]
                rel_zh = relation_map[relation]
                sentence = f"关于{head},{rel_zh}:{tail}"
                if sentence not in graph_context:
                    graph_context.append(
                        Document(
                            page_content=sentence,
                            metadata={"source": "graph_1hop", "keywords": word},
                        )
                    )

        cql02 = f"""
            match (s:症状)<-[:has_symptom]-(d:疾病)-[r]->(t)
            where (d.name contains $word or s.name = $word)
              and type(r) in {GRAPH_EDGE_RELATIONS}
            return s.name as symptom,d.name as disease,type(r) as relation,t.name as tail_name
            limit {GRAPH_CYPHER_LIMIT}
        """
        results = graph.run(cql02, parameters={"word": word})
        if results:
            for res in results:
                symptom = res["symptom"]
                disease = res["disease"]
                tail = res["tail_name"]
                relation = res["relation"]
                rel_zh = relation_map[relation]
                sentence = f"若出现{symptom}，可能指向疾病{disease},其{rel_zh}:{tail}"
                if sentence not in graph_context:
                    graph_context.append(
                        Document(
                            page_content=sentence,
                            metadata={"source": "graph_2hop", "keywords": word},
                        )
                    )
    return graph_context[:GRAPH_CONTEXT_LIMIT]


relation_map = {
    "recommeded_drugs": "推荐吃的药",
    "has_symptom": "症状包括",
    "not_eat": "绝对忌口",
    "doeat": "建议吃",
}

STOP_WORDS = ["严重", "什么", "可能", "缓解", "感觉", "怎么回事"]
# 图检索专用：过滤通用词/量词/口语词，避免 contains 子串误命中
GRAPH_STOPWORDS = set(STOP_WORDS) | {
    "内容", "控制", "小儿", "牛奶", "酱菜",
    "患者", "哪些", "原因", "增加", "以下", "不能", "医生", "提供", "根据",
    "检索", "建议", "如下", "其他", "主要", "常见", "导致", "引起", "使用",
    "相关", "可能", "一般", "如果", "以及", "这些", "进行", "出现", "宜吃", "忌吃", "食物", "饮食", "症状", "治疗", "预防", "检查",
    "并发症", "科室"
}
GRAPH_KEYWORD_LIMIT = int(os.getenv("GRAPH_KEYWORD_LIMIT", "5"))
GRAPH_CONTEXT_LIMIT = int(os.getenv("GRAPH_CONTEXT_LIMIT", "10"))
GRAPH_CYPHER_LIMIT = int(os.getenv("GRAPH_CYPHER_LIMIT", "10"))
GRAPH_RELATION_TYPES = ["has_symptom", "doeat", "not_eat", "recommeded_drugs"]
GRAPH_EDGE_RELATIONS = ["recommeded_drugs", "not_eat", "doeat"]
GRAPH_WEIGHT = float(os.getenv("GRAPH_WEIGHT", "0.1"))


def extract_medical_keywords(question):
    words = jieba.lcut(question)
    sett = set()
    result = []
    for word in words:
        word = word.strip()
        if len(word) < 2 or word.isdigit():
            continue
        if word.replace(".", "").replace("%", "").isdigit():
            continue
        if word in GRAPH_STOPWORDS or word in sett:
            continue
        sett.add(word)
        result.append(word)
        if len(result) >= GRAPH_KEYWORD_LIMIT:
            break
    return result


def reciprocal_rank_fusion(result: dict, k=60, top_n=20):
    print("===各路检索结果===")
    source_name_map = {
        "vector": "向量检索结果：",
        "bm25": "BM25检索结果：",
        "graph": "图检索结果：",
    }
    for source, docs in result.items():
        source_name = source_name_map.get(source, "未知来源")
        print(f"{source_name}召回了{len(docs)}条文档")
        for i, doc in enumerate(docs):
            print(f"{source_name}{i + 1}. {doc.page_content}")

    doc_scores = {}
    doc_map = {}
    weigths = {"vector": 0.2, "bm25": 0.4, "graph": GRAPH_WEIGHT}
    for source, docs in result.items():
        weight = weigths.get(source, 0)
        for rank, doc in enumerate(docs):
            content = doc.page_content
            doc_map[content] = doc
            doc_scores[content] = doc_scores.get(content, 0) + weight * (1 / (rank + k))

    sorted_contents = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
    rrf_result = [doc_map[c] for c in sorted_contents[:top_n]]
    print(f"融合排序后总共召回了{len(rrf_result)}条文档")
    print("===融合排序结果===")
    for i, doc in enumerate(rrf_result):
        print("+" * 20)
        print(f"第{i + 1}条文档: {doc.page_content}")
    return rrf_result


def reranker(inputs: dict, top_n=20, score_threshold: float = 0.1):
    query = inputs["query"]
    docs = inputs["docs"]
    if not docs:
        return []

    api_key = os.getenv("SILICON_API_KEY") or os.getenv("BAAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "缺少 reranker API Key：请在 .env 设置 SILICON_API_KEY 或 BAAI_API_KEY"
        )
    reranker_url = os.getenv(
        "RERANK_BASE_URL", "https://api.siliconflow.cn/v1/rerank"
    )
    payload = {
        "model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        "query": query,
        "documents": [doc.page_content for doc in docs],
        "top_n": top_n,
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(reranker_url, json=payload, headers=headers, timeout=10)
    response.raise_for_status()
    results = response.json().get("results", [])

    print("===reranker精排打分详情===")
    rerank_docs = []
    for item in results:
        idx = item["index"]
        score = item["relevance_score"]
        doc = docs[idx]
        print(f"[精排得分如下：{score:.4f}] {doc.page_content}")
        if score > score_threshold:
            doc.metadata["rerank_score"] = score
            rerank_docs.append(doc)
    return rerank_docs


def get_session_history(session_id: str):
    if session_id not in store:
        history = InMemoryChatMessageHistory()
        history.add_message(
            SystemMessage(
                """
            你是一个严谨的医疗专家。请基于提供的【综合检索结果】，回答用户的问题。
            【回答要求】
            1、只用【综合检索结果】中的内容回答；检索内容为空或不含答案时，直接回答“资料中没有”。
            2、数值必须与原文逐字一致，不得换算、推算或补充。
            3、不得在回答开头或正文写“根据检索结果”“检索结果未包含某病”等前置声明。
            4、在回答的末尾，添加温馨提示：“本建议仅供参考，不能代替专业医生的诊断”。
            """
            )
        )
        store[session_id] = history
    return store[session_id]


def look_rewrited_query(rewrited_query):
    print("=====改写后的问题如下====")
    print(rewrited_query)
    return rewrited_query


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个医疗查询优化助手。请结合用户的历史记录和用户最新问题，将其改写为一个独立、完整且语义清晰的检索查询词，用于检索相关的内容。只输出一行查询词，不超过15个字；不得回答问题、不得解释、不得引用或复述检索内容；不得写“根据检索结果”“未包含某病”等前置声明",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}"),
    ]
)
rewrite_first_query_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个医疗检索词优化助手。请提取用户口语化问题中的医疗诉求和专业术语，去除无关的生活背景描述，输出一句精简的检索词（不超过15个字）。只输出一行查询词，不得回答问题、不得解释、不得引用或复述检索内容；不得写“根据检索结果”“未包含某病”等前置声明",
        ),
        ("human", "{query}"),
    ]
)


def rewrite_question(input_dict):
    history = input_dict["history"]
    if len(history) == 1:
        query = input_dict["query"]
        if len(query) < 10:
            return look_rewrited_query(query)
        fist_query_rewite_chain = (
            rewrite_first_query_prompt
            | llm
            | StrOutputParser()
            | RunnableLambda(look_rewrited_query)
        )
        return fist_query_rewite_chain.invoke(input_dict)
    rewrite_chain = rewrite_prompt | llm | StrOutputParser() | RunnableLambda(look_rewrited_query)
    return rewrite_chain.invoke(input_dict)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个医疗专家，擅长检索内容并回答用户问题。只使用检索内容回答；检索内容为空或不含答案时，直接回答“资料中没有”。不得写“根据检索结果”“未包含某病”等前置声明；数值必须与原文逐字一致，不得换算、推算或补充。检索内容:{context}",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}"),
    ]
)


def look_retrieved_content(docs):
    print("=====检索到的内容如下====")
    for i, doc in enumerate(docs):
        print(f"第{i + 1}条检索结果为：{doc.page_content}")
    return "\n".join(doc.page_content for doc in docs)


def build_runtime(args):
    """初始化向量库、BM25、Neo4j 与 RAG 链；--help 时不会执行到这里"""
    global embedding_model, llm, index, graph, bm25retriever, similarityretriever

    embedding_model = build_embedding_model(args)
    llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME"),
        api_key=os.getenv("AGNES_API_KEY"),
        base_url=os.getenv("AGNES_BASE_URL"),
    )

    print(
        f"向量库：dir={args.persist_dir}, collection={args.collection}, "
        f"provider={args.embed_provider}"
    )
    index = Chroma(
        collection_name=args.collection,
        persist_directory=args.persist_dir,
        embedding_function=embedding_model,
    )
    all_documents = get_all_documents(index)
    print(f"向量库文档总数：{len(all_documents)}")

    bm25retriever = BM25Retriever.from_documents(
        all_documents, preprocess_func=jieba_process
    )
    bm25retriever.k = 10
    similarityretriever = index.as_retriever(
        search_type="similarity", search_kwargs={"k": 10}
    )
    graph = py2neo.Graph(
        os.getenv("NEO4J_URL", "bolt://localhost:7687"),
        auth=(
            os.getenv("NEO4J_USER", "neo4j"),
            os.getenv("NEO4J_PASSWORD", "jsl011127"),
        ),
    )

    parallel_retriever = RunnableParallel(
        vector=(lambda x: x["query"]) | similarityretriever,
        bm25=(lambda x: x["query"]) | bm25retriever,
        graph=(lambda x: x["query"]) | RunnableLambda(retrieve_from_graph),
    )
    final_retriever = (
        RunnablePassthrough.assign(
            docs=parallel_retriever | RunnableLambda(reciprocal_rank_fusion)
        )
        | RunnableLambda(reranker)
    )

    rewrite_chain = RunnableLambda(rewrite_question)
    rag_chain = (
        {
            "query": lambda x: x["query"],
            "history": lambda x: x["history"],
            "context": rewrite_chain
            | {"query": RunnablePassthrough()}
            | final_retriever
            | RunnableLambda(look_retrieved_content),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="query",
        history_messages_key="history",
    )


def interactive_loop(rag_with_history):
    print("====医疗专家====")
    while True:
        input_text = input("请输入你的问题：")
        if input_text == "退出":
            break
        result = rag_with_history.stream(
            {"query": input_text},
            config={"configurable": {"session_id": "001"}},
        )
        print("医疗专家回答如下:")
        for chunk in result:
            print(chunk, end="", flush=True)
        print()


def main():
    args = parse_args()
    rag_with_history = build_runtime(args)
    interactive_loop(rag_with_history)


if __name__ == "__main__":
    main()
