from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
load_dotenv(override=True)

embedding_model=OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
)

index = Chroma(persist_directory="vector_store/minfadian", embedding_function=embedding_model)
# 直接去库里按元数据找这两条
res = index.get(where={"article_id": "第五百零二条"})
print("--- 第502条切块内容 ---")
for txt in res["documents"]:
    print(repr(txt[:300])) # 打印前300个字符

res2 = index.get(where={"article_id": "第四百五十八条"})
print("\n--- 第458条切块内容 ---")
for txt in res2["documents"]:
    print(repr(txt[:300]))