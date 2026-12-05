import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv(override=True)

# 1. 初始化与入库完全一致的 Embedding 模型
embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,
)


def init_qdrant_vector_store(
    collection_name: str = "medical_knowledge",
    qdrant_uri: str | None = "http://localhost:6333",
    persist_dir: str = "vector_store/yiliao_qdrant",
) -> tuple[QdrantClient, QdrantVectorStore]:
    """初始化 Qdrant 客户端与 LangChain VectorStore"""
    # 若传入 qdrant_uri 则连接服务端，否则读取本地持久化目录
    if qdrant_uri:
        client = QdrantClient(url=qdrant_uri)
    else:
        client = QdrantClient(path=persist_dir)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embedding_model,
    )
    return client, vector_store


def search_medical_knowledge(
    vector_store: QdrantVectorStore,
    query: str,
    top_k: int = 3,
    disease_name: str | None = None,
    section: str | None = None,
    yibao_status: str | None = None,
):
    """
    执行医疗知识检索（支持按元数据过滤）
    :param query: 查询问题
    :param top_k: 返回的最相似文档数量
    :param disease_name: 可选过滤条件，如 "百日咳"
    :param section: 可选过滤条件，如 "overview" / "cause" / "treatment" / "diet"
    :param yibao_status: 可选过滤条件，如 "是" / "否"
    """
    # 动态构建 Qdrant Filter（注意 LangChain 默认把 metadata 存放在 payload["metadata"] 下）
    must_conditions = []
    if disease_name:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.disease_name",
                match=models.MatchValue(value=disease_name),
            )
        )
    if section:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.section",
                match=models.MatchValue(value=section),
            )
        )
    if yibao_status:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.yibao_status",
                match=models.MatchValue(value=yibao_status),
            )
        )

    qdrant_filter = models.Filter(must=must_conditions) if must_conditions else None

    # 执行带余弦相似度分数的检索
    results = vector_store.similarity_search_with_score(
        query=query,
        k=top_k,
        filter=qdrant_filter,
    )
    return results


if __name__ == "__main__":
    collection_name = "medical_knowledge"

    # 方式 A：连接上传代码中的 Qdrant 服务（http://localhost:6333）
    client, vector_store = init_qdrant_vector_store(
        collection_name=collection_name,
        qdrant_uri="http://localhost:6333",
    )

    # 方式 B：如果你使用的是提示词中的本地目录存储，请注释掉方式 A 并取消下方注释
    # client, vector_store = init_qdrant_vector_store(
    #     collection_name=collection_name,
    #     qdrant_uri=None,
    #     persist_dir="vector_store/yiliao_qdrant",
    # )

    try:
        # 示例 1：纯语义相似度检索（带分数）
        query_1 = "肺气肿有什么典型症状，平时饮食需要注意什么？"
        print(f"=== 查询 1：{query_1} ===")
        docs_with_scores = search_medical_knowledge(vector_store, query=query_1, top_k=3)
        for idx, (doc, score) in enumerate(docs_with_scores, start=1):
            print(f"\n[Top {idx}] 相似度分数: {score:.4f}")
            print(f"元数据: {doc.metadata}")
            print(f"内容:\n{doc.page_content}")

        # 示例 2：带元数据过滤的精准检索（例如只查“治疗方式/药物”模块）
        query_2 = "常用什么药物治疗？"
        print(f"\n=== 查询 2（限定 section='treatment'）：{query_2} ===")
        filtered_docs = search_medical_knowledge(
            vector_store,
            query=query_2,
            top_k=2,
            section="treatment",
        )
        for idx, (doc, score) in enumerate(filtered_docs, start=1):
            print(f"\n[Top {idx}] 相似度分数: {score:.4f}")
            print(f"疾病: {doc.metadata.get('disease_name')} | 模块: {doc.metadata.get('section')}")
            print(f"内容:\n{doc.page_content}")

        # 示例 3：转换为标准的 LangChain Retriever（方便接入 RAG 链）
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3},
        )
        rag_docs = retriever.invoke("感冒发烧吃什么好？")
        print(f"\n=== Retriever 召回文档数: {len(rag_docs)} ===")

    finally:
        # 务必关闭客户端（尤其是本地 path 模式，否则会锁定存储文件夹）
        client.close()