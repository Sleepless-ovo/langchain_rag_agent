from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_milvus import Milvus
load_dotenv(override=True)
embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)
milvus_uri="http://localhost:19530"
collection_name="medical_knowledge"

#加载向量库
vector_store=Milvus(
    embedding_function=embedding_model,
    collection_name=collection_name,
    connection_args={"uri":milvus_uri},
)

input_text="苯中毒需要注意什么？"
# input_text="介绍一下喘息样支气管炎"
retriever_documents=vector_store.similarity_search(
    query=input_text,
    k=3,
    expr='section=="diet" and yibao_status=="否"'   #元数据过滤
)
# print(retriever_documents)

for res in retriever_documents:
    print('-----------------')
    print(res.page_content)


