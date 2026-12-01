"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/30 16:47
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
import jieba
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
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
#向量相似度检索   稠密检索
# retriever=index.as_retriever(search_type="similarity",search_kwargs={"k":3})
all_texts = index.get(include=['documents','metadatas'])
# print(all_texts)
all_documents=[Document(page_content=text,metadata=meta) for text,meta in zip(all_texts['documents'],all_texts['metadatas'])]

stopwords = ["的","我","你","他","她","它","这个","那个","请问","吗","？","！","(",")","[","]","{","}","#","<",">"]
# def jieba_process(text: str) -> list[str]:
#     result = []
#     jieba_result = jieba.lcut(text)
#     # 没有去除停用词的结果
#     print("没有去除停用词的结果：")
#     print(jieba_result)
#     for word in jieba_result:
#         if word not in stopwords and len(word) > 1:  # 过滤停用词
#             result.append(word)
#     # 去除停用词的结果
#     print("去除停用词的结果：")
#     print(result)
#     return result

def jieba_process(text: str) -> list[str]:
    return [word for word in jieba.lcut(text) if word not in stopwords and len(word) > 1]

bm25retriever = BM25Retriever.from_documents(
    all_documents,
    preprocess_func=jieba_process,
)

bm25retriever.k = 3  # 设置检索结果数量
result = bm25retriever.invoke("我在北京工作生活，但去年在海南三亚买了一套度假房。最近想办不动产权证，但我实在没空跑那么远。请问这个手续能不能在北京这边的房管局就近办理？还是说必须回海南当地办？")
print(result)

# similarityretriever = index.as_retriever(search_type="similarity",search_kwargs={"k":3})
# result = similarityretriever.invoke("我在北京工作生活，但去年在海南三亚买了一套度假房。最近想办不动产权证，但我实在没空跑那么远。请问这个手续能不能在北京这边的房管局就近办理？还是说必须回海南当地办？")
# print(result)










