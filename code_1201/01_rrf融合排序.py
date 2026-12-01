"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/1 09:30
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
import jieba
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_community.retrievers import BM25Retriever

embedding_model=OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)
index=Chroma(
    persist_directory="vector_store/minfadian",
    embedding_function=embedding_model,
)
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
stopwords = ["了","的","我","你","他","她","它","这个","那个","请问","吗","？","！","(",")","[","]","{","}","#","<",">"]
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

result = final_retriever.invoke("我想跟一家公司签合同，但不太放心，想去查一下这家公司的注册信息，比如法定代表人、注册资本这些。请问登记机关有义务把这些信息公开吗？我能查到吗？")
print("===融合排序结果===")
print(result)















