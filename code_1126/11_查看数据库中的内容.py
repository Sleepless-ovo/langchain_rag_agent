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
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embedding_model=OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False, #长文本检查
)

index=Chroma(
    persist_directory='vector_store/minfadian',
    embedding_function=embedding_model,
    collection_name="minfadian",
)

print("向量总数：",index._collection.count())
#查看数据库中的内容
# result=index.get(include=['embeddings',"documents"])
# print(result)

# 检索
# retriever=index.as_retriever(
#     search_type="similarity",
#     search_kwargs={"k": 3}  # 用 k 代替 max_results,
# )
#
# result=retriever.invoke("婚姻")
# print(result)

retriever=index.as_retriever(
    search_type="mmr",
    search_kwargs={"score_threshold": 0.8,"k": 3}  # 用 k 代替 max_results,
)

result=retriever.invoke("宅基地")
print(len(result))

for doc in result:
    # 1. 安全地获取元数据（如果键不存在，返回空字符串）
    bian = doc.metadata.get('编', '')
    zhang = doc.metadata.get('章', '')
    jie = doc.metadata.get('节', '')

    # 2. 用列表收集存在的标题
    titles = []
    if bian: titles.append(f"【{bian}】")
    if zhang: titles.append(f"【{zhang}】")
    if jie: titles.append(f"【{jie}】")

    # 3. 拼接
    prefix = "".join(titles)

    # 4. 打印（注意：因为你的 page_content 里面已经包含了前缀，所以这里不要把 prefix 和 content 一起打印，不然会重复！）
    print(f"--- 检索结果 ---")
    print(doc.page_content)
    print("-" * 40)
