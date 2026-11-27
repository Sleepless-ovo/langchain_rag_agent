"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 15:52
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_openai import OpenAIEmbeddings

embedding_model=OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False, #长文本检查
)

# result = embedding_model.embed_query("你好")
# print("向量的维度为",len(result))
# print(result)

from langchain_community.document_loaders import UnstructuredWordDocumentLoader
import re
import json

def clean_content(documents: list):
    cleaned_documents = []
    for document in documents:
        text = document.page_content

        # 1) 将多个\n替换为两个（清理多余空行）
        text = re.sub(r"\n{2,}", "\n\n", text)

        # 2) 暴力切除目录：直接找“第一条”这三个字的位置！
        # 因为目录里绝对没有“第一条”的正文，只有正文开始才会有
        first_tiao_index = text.find("第一条")
        if first_tiao_index != -1:
            text = text[first_tiao_index:]

        # 3) 暴力去除页码：不管它是全角还是半角，直接替换掉
        # 使用 replace 把常见的几种横线页码都干掉
        text = text.replace("－1－", "").replace("－2－", "")
        text = text.replace("-1-", "").replace("-2-", "")
        text = text.replace("—1—", "").replace("—2—", "")

        # 如果你担心后面还有更多的页码（比如 3、4、5），可以用正则一把梭：
        text = re.sub(r"[-－—]\s*\d+\s*[-－—]", "", text)

        # 4) 去除首尾空格和换行
        text = text.strip()

        # 将清洗后的文本，放回Document的 page_content中
        document.page_content = text

        # 5) 修改元数据的类型
        allowed_type = (int, float, bool, str)
        for key, value in document.metadata.items():
            if not isinstance(value, allowed_type):
                try:
                    document.metadata[key] = json.dumps(value, ensure_ascii=False)
                except:
                    document.metadata[key] = str(value)

        cleaned_documents.append(document)
    return cleaned_documents

# 1、加载docx文档
# 获取当前脚本所在绝对路径
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir, 'data', 'minfadian.docx')

# 加载 Word 文档（加载整体内容）
docx_documents = UnstructuredWordDocumentLoader(
    file_path,
    mode="single",
    strategy="fast"
).load()

# 2.文档清洗
docx_documents = clean_content(docx_documents)

# 按照层级进行分块
from langchain_text_splitters import MarkdownHeaderTextSplitter

# 将文本变成markdown格式
def docx_to_markdown(text: str):
    text = re.sub(r"^(附则.*)", r"### \1", text, flags=re.M)
    # 匹配全角空格 \u3000 或半角空格
    text = re.sub(r"^(第[一二三四五六七八九十百千]+编[\s\u3000]+.*)", r"# \1", text, flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+分编[\s\u3000]+.*)", r"## \1", text, flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+章[\s\u3000]+.*)", r"### \1", text, flags=re.M)
    text = re.sub(r"^(第[一二三四五六七八九十百千]+节[\s\u3000]+.*)", r"#### \1", text, flags=re.M)
    # 注意：条的话，有时候不仅有空格，后面直接跟正文，所以用 \s+ 或者单个全角空格都可以
    text = re.sub(r"^(第[零一二三四五六七八九十百千]+条[\s\u3000]+.*)", r"##### \1", text, flags=re.M)
    return text

# 1.将文本变成markdown格式
text_markdown = docx_to_markdown(docx_documents[0].page_content)
# print(text_markdown)

# 2.设置切分规则
headers_to_split_on=[
    ('#','编'),
    ('##','分编'),
    ('###','章'),
    ('####','节'),
    ('#####','条')
]

text_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False, #保留标题文本内容
)

# 3.执行切分
result = text_splitter.split_text(text_markdown)

from langchain_chroma import Chroma

# 之前已经生成了包含 enriched_content 的 Document 列表
# 是在循环里直接处理，先收集到一个新列表里：
enriched_documents = []
for text_doc in result:
    bian = text_doc.metadata.get('编', '')
    zhang = text_doc.metadata.get('章', '')
    enriched_content = f"【{bian}】【{zhang}】\n{text_doc.page_content}"
    text_doc.metadata['编'] = bian
    text_doc.metadata['章'] = zhang
    # 更新 Document 的内容，元数据保持原样
    text_doc.page_content = enriched_content
    enriched_documents.append(text_doc)

print(f"准备入库的文档块数: {len(enriched_documents)}")

# 存入向量库，并持久化到本地目录
vectorstore = Chroma.from_documents(
    documents=enriched_documents,
    embedding=embedding_model,
    persist_directory="vector_store/minfadian",  # 指定持久化目录，防止数据丢失
    collection_name="minfadian_v2"
)
print("向量入库完成")
print(f"总数量为: {vectorstore._collection.count()}")