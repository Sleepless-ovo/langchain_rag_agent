"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/4 16:06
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
from graphrag_llm.completion import create_completion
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
import asyncio
import pandas as pd
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_entities,
    read_indexer_reports,
)
# 注意：这里换成了 Global 相关的类
from graphrag.query.structured_search.global_search.community_context import (
    GlobalCommunityContext,
)
from graphrag.query.structured_search.global_search.search import GlobalSearch

# ================= 1. 加载全局搜索需要的数据 =================
INPUT_DIR = "./output"
COMMUNITY_TABLE = "communities"
COMMUNITY_REPORT_TABLE = "community_reports"
ENTITY_TABLE = "entities"
COMMUNITY_LEVEL = 2  # 社区层级

# 读取 parquet 文件
community_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_TABLE}.parquet")
entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")

# 使用官方适配器处理数据
communities = read_indexer_communities(community_df, report_df)
reports = read_indexer_reports(report_df, community_df, COMMUNITY_LEVEL)
entities = read_indexer_entities(entity_df, community_df, COMMUNITY_LEVEL)

# ================= 2. 构建全局上下文 =================
# 全局搜索不需要向量库（LanceDB），只需要社区报告和实体
context_builder = GlobalCommunityContext(
    community_reports=reports,
    communities=communities,
    entities=entities,  # 可选，用于计算社区权重
    tokenizer=tokenizer,  # 用之前初始化好的 tokenizer
)

# ================= 3. 配置并创建全局搜索引擎 =================
# Map-Reduce 的上下文参数
context_builder_params = {
    "use_community_summary": False,  # False 表示使用完整的社区报告，True 使用简短摘要
    "shuffle_data": True,
    "include_community_rank": True,
    "min_community_rank": 0,
    "community_rank_name": "rank",
    "include_community_weight": True,
    "community_weight_name": "occurrence weight",
    "normalize_community_weight": True,
    "max_tokens": 12_000,  # 根据模型上下文窗口调整
    "context_name": "Reports",
}

# Map 阶段的 LLM 参数
map_llm_params = {
    "max_tokens": 1000,
    "temperature": 0.0,
}

# Reduce 阶段的 LLM 参数
reduce_llm_params = {
    "max_tokens": 2000,
    "temperature": 0.0,
}

search_engine = GlobalSearch(
    model=chat_model,
    context_builder=context_builder,
    tokenizer=tokenizer,
    max_data_tokens=12_000,
    map_llm_params=map_llm_params,
    reduce_llm_params=reduce_llm_params,
    allow_general_knowledge=False,  # 是否允许模型使用外部知识（设为 True 可能增加幻觉）
    json_mode=False,
    context_builder_params=context_builder_params,
    response_type="Multiple Paragraphs",  # 回答格式
)


# ================= 4. 执行搜索 =================
async def run_global_query():
    # 全局搜索适合回答宏观问题
    question = "这份文档主要讲了什么？有哪些核心主题？"
    print(f"\n开始全局搜索：{question}\n")

    result = await search_engine.search(question)
    print(result.response)


if __name__ == "__main__":
    asyncio.run(run_global_query())