"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/30 11:51
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader,UnstructuredWordDocumentLoader
import re
import json
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  #按固定字符分块


embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False, #长文本检查
)
def clean_content(documents :list):
    cleaned_documents=[]
    for document in documents:
        text=document.page_content
        #进行清洗处理
        #1)将多个\n替换成1个
        text=re.sub("\n{2,}","\n",text)
        #2)将目录去掉
        text=re.sub("中华人民共和国民法典(.*?)附　　则","",text,flags=re.DOTALL)
        #3)去除左右两边的空白
        text=text.strip()
        #4)去除文档中多余－1－    －2－
        text=re.sub("\n－1－\n－2－","",text)

        #将清洗后的文本，放回Document的 page_content中
        document.page_content=text
        #2、修改元数据的类型(int、float、bool、str),将不是int、float、bool、str 替换成json格式，
        allowed_type=(int,float,bool,str)
        for key,value in document.metadata.items():
            if not isinstance(value,allowed_type):  #类型不是 int、float、bool、str  替换成json格式，
                try:
                    document.metadata[key]=json.dumps(value,ensure_ascii=False) #转换成json格式
                except:
                    document.metadata[key]=str(value)  #如果转换失败，强制转换成str
        #将处理完成的document存入列表
        cleaned_documents.append(document)
    return cleaned_documents

#1、加载docx文档
docx_documents = UnstructuredWordDocumentLoader("data/minfadian.docx",mode="single",strategy="fast").load() #加载整个内容
#2、清洗文档
docx_documents = clean_content(docx_documents)
# print(docx_documents)
#3、文档分块
# from langchain_text_splitters import CharacterTextSplitter  #按固定字符分块
# text_splitter=CharacterTextSplitter(
#     separator="\n",
#     chunk_size=1024,
#     chunk_overlap=100
# )
# result=text_splitter.split_documents(docx_documents)
# print(f"总共分成了{len(result)}块")
# for i,text in enumerate(result):
#     print(f"第{i+1}内容为：{text.page_content}")


#按照层级进行分块
from langchain_text_splitters import MarkdownHeaderTextSplitter
#将文本变成markdown格式
def docx_to_markdown(text:str):

    text=re.sub(r"^(第[一二三四五六七八九十百千]+编[\s]+.*)",r"# \1",text,flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+分编[\s]+.*)", r"## \1", text, flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+章[\s]+.*)", r"### \1", text, flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+节[\s]+.*)", r"#### \1", text, flags=re.M)
    text = re.sub(r"^(第[零一二三四五六七八九十百千]+条[\s]+.*)", r"##### \1", text, flags=re.M)

    return text

#将文本变成markdown格式
text_markdown=docx_to_markdown(docx_documents[0].page_content)
# print(text_markdown)
#进行切分
headers_to_split_on=[
    ('#','编'),
    ('##','分编'),
    ('###','章'),
    ('####','节'),
    ('#####','条')
]
text_spliter=MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False, #保留标题文本内容
)
text_splitter=RecursiveCharacterTextSplitter(chunk_size=512)
result=text_spliter.split_text(text_markdown)
# print(f"总共分成了{len(result)}块")
# for i,text in enumerate(result):
#     print(f"第{i+1}内容为：{text.page_content}")

#  提取唯一  条号  article_id存入元数据，过滤非  具体法条的分块，生成固定ids
valid_docs, doc_ids = [], []
for i, doc in enumerate(result):
    m = re.match(r"^(第[零一二三四五六七八九十百千]+条)", doc.metadata.get("条", ""))
    if not m:
        continue
    doc.metadata["article_id"] = m.group(1)

    # --- 新增：清洗正文，只保留"第x条"及后面的内容，剥离前面的 ### 标题 ---
    match_content = re.search(r"(第[零一二三四五六七八九十百千]+条.*)", doc.page_content, re.DOTALL)
    if match_content:
        doc.page_content = match_content.group(1).strip()
    # ---------------------------------------------------------------

    valid_docs.append(doc)
    doc_ids.append(f"minfadian_{i}_{m.group(1)}")
    # print("valid_docs:",valid_docs)
    # print("doc_ids:",doc_ids)

# 防止多次运行，重复入库
presist_dir="vector_store/minfadian"
import shutil
if os.path.exists(presist_dir):  #如果目录存在，删除
    shutil.rmtree(presist_dir)

# 入库（注意：这里把 result 改成了 valid_docs，并加上了 ids 参数）
index=Chroma.from_documents(
    valid_docs,            # 1. 改为过滤后的 valid_docs
    embedding_model,
    ids=doc_ids,           # 2. 传入固定 ID，防止重复和覆盖
    persist_directory=presist_dir
)
print("向量入库完成")
print(f"总数量为:{index._collection.count()}")

























