"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/5 11:47
@Desc    : 
@Version : 1.0
"""

from pymilvus import connections

# 连接到本地的 Milvus (如果是远程服务器，请将 localhost 替换为服务器 IP)
connections.connect(
  alias="default",
  host='localhost',
  port='19530'
)

print("成功连接到 Milvus 服务端！")
