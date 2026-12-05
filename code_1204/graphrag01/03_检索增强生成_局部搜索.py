"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/4 15:33
@Desc    : 
@Version : 1.0
"""

import os

import pandas as pd
from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.indexer_adapters import (
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.query.question_gen.local_gen import LocalQuestionGen
from graphrag.query.structured_search.local_search.mixed_context import (
    LocalSearchMixedContext,
)
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag_vectors import (
    IndexSchema,
    VectorStoreConfig,
    VectorStoreType,
    create_vector_store,
)
INPUT_DIR = "./output"
LANCEDB_URI = f"{INPUT_DIR}/lancedb"

COMMUNITY_REPORT_TABLE = "community_reports"
ENTITY_TABLE = "entities"
COMMUNITY_TABLE = "communities"
RELATIONSHIP_TABLE = "relationships"
# COVARIATE_TABLE = "covariates"
TEXT_UNIT_TABLE = "text_units"
COMMUNITY_LEVEL = 2

# read nodes table to get community and degree data
entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
community_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_TABLE}.parquet")

entities = read_indexer_entities(entity_df, community_df, COMMUNITY_LEVEL)

# load description embeddings to an in-memory lancedb vectorstore
# to connect to a remote db, specify url and port values.
description_embedding_store = create_vector_store(
    config=VectorStoreConfig(type=VectorStoreType.LanceDB, db_uri=LANCEDB_URI),
    index_schema=IndexSchema(index_name="entity_description"),
)
description_embedding_store.connect()

print(f"Entity count: {len(entity_df)}")
entity_df.head()

relationship_df = pd.read_parquet(f"{INPUT_DIR}/{RELATIONSHIP_TABLE}.parquet")
relationships = read_indexer_relationships(relationship_df)

print(f"Relationship count: {len(relationship_df)}")
relationship_df.head()

report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
reports = read_indexer_reports(report_df, community_df, COMMUNITY_LEVEL)

print(f"Report records: {len(report_df)}")
report_df.head()

text_unit_df = pd.read_parquet(f"{INPUT_DIR}/{TEXT_UNIT_TABLE}.parquet")
text_units = read_indexer_text_units(text_unit_df)

print(f"Text unit records: {len(text_unit_df)}")
text_unit_df.head()

from graphrag_llm.config import ModelConfig
from graphrag_llm.embedding import create_embedding
from dotenv import load_dotenv
load_dotenv(override=True)
from graphrag_llm.completion import create_completion  # <-- 新增
from graphrag.tokenizer.get_tokenizer import get_tokenizer

chat_config = ModelConfig(
    type="litellm",
    model_provider="openai",
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("LLM_API_KEY"),
    api_base=os.getenv("LLM_BASE_URL"),
)
chat_model = create_completion(chat_config)

embedding_config = ModelConfig(
    type="litellm",
    model_provider="openai",
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL"),
)

text_embedder = create_embedding(embedding_config)

tokenizer = get_tokenizer(chat_config)

# ... 你已有的代码 ...

# 补充导入
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey

# 1. 构建上下文构建器
context_builder = LocalSearchMixedContext(
    community_reports=reports,
    text_units=text_units,
    entities=entities,
    relationships=relationships,
    covariates=None,  # 你未运行 covariates 索引，设为 None
    entity_text_embeddings=description_embedding_store,
    embedding_vectorstore_key=EntityVectorStoreKey.ID,
    text_embedder=text_embedder,
    tokenizer=tokenizer,
)

# 2. 配置上下文参数（可选，以下为官方示例常用值）
local_context_params = {
    "text_unit_prop": 0.5,
    "community_prop": 0.1,
    "conversation_history_max_turns": 5,
    "top_k_mapped_entities": 10,
    "top_k_relationships": 10,
    "include_entity_rank": True,
    "include_relationship_weight": True,
    "max_tokens": 12_000,
}

model_params = {
    "max_tokens": 2_000,
    "temperature": 0.0,
}

# 3. 创建 LocalSearch 引擎
search_engine = LocalSearch(
    model=chat_model,
    context_builder=context_builder,
    tokenizer=tokenizer,
    model_params=model_params,
    context_builder_params=local_context_params,
    response_type="Multiple Paragraphs",
)

# 4. 执行异步搜索
import asyncio

# async def run_query():
#     question = "《大数据时代》的作者是谁？这本书探讨了什么核心活动？"
#     result = await search_engine.search(question)
#     print(result.response)
#
# asyncio.run(run_query())

async def main():
    print("====欢迎使用智能系统====")
    while True:
        question = input("请输入问题（输入 'quit' 退出）：")
        if question.lower() in ['quit', 'exit']:
            print("再见！")
            break
        if not question.strip():
            continue

        print("正在思考中...\n")
        result = await search_engine.search(question)
        print(result.response)
        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    asyncio.run(main())