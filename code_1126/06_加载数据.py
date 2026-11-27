"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/26 11:16
@Desc    : 
@Version : 1.0
"""

import os
from langchain_community.document_loaders import TextLoader, UnstructuredWordDocumentLoader

# # 自动获取当前脚本所在的绝对路径（会准确定位到 code_1126 文件夹）
# base_dir = os.path.dirname(os.path.abspath(__file__))
#
# # 拼接绝对路径
# file_path = os.path.join(base_dir, 'data', 'sunzibingfa.txt')
#
# # 加载文档
# text_documents = TextLoader(file_path, encoding='utf-8').load()
# print(text_documents)

# 2、加载docx文档
# 1. 获取当前脚本所在绝对路径
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir, 'data', 'minfadian.docx')

# 2. 加载 Word 文档（加载整体内容）
docx_documents = UnstructuredWordDocumentLoader(
    file_path,
    mode="single",
    strategy="fast"
).load()

print(docx_documents)