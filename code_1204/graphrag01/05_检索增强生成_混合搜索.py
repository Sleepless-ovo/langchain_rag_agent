"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/4 17:12
@Desc    : 
@Version : 1.0
"""

import asyncio
import os

import pandas as pd
from dotenv import load_dotenv
from graphrag.config.models.drift_search_config import DRIFTSearchConfig
from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.query.structured_search.drift_search.drift_context import (
    DRIFTSearchContextBuilder,
)
from graphrag.query.structured_search.drift_search.search import DRIFTSearch
from graphrag.tokenizer.get_tokenizer import get_tokenizer
from graphrag_llm.completion import create_completion
from graphrag_llm.config import ModelConfig
from graphrag_llm.embedding import create_embedding
from graphrag_vectors import (
    IndexSchema,
    VectorStoreConfig,
    VectorStoreType,
    create_vector_store,
)

load_dotenv(override=True)

INPUT_DIR = "./output"
LANCEDB_URI = f"{INPUT_DIR}/lancedb"

COMMUNITY_REPORT_TABLE = "community_reports"
ENTITY_TABLE = "entities"
COMMUNITY_TABLE = "communities"
RELATIONSHIP_TABLE = "relationships"
TEXT_UNIT_TABLE = "text_units"
COMMUNITY_LEVEL = 2

# ================= 1. 读取 Parquet 与向量库 =================
entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
community_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_TABLE}.parquet")
relationship_df = pd.read_parquet(f"{INPUT_DIR}/{RELATIONSHIP_TABLE}.parquet")
report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
text_unit_df = pd.read_parquet(f"{INPUT_DIR}/{TEXT_UNIT_TABLE}.parquet")

communities = read_indexer_communities(community_df, report_df)
entities = read_indexer_entities(entity_df, community_df, COMMUNITY_LEVEL)
relationships = read_indexer_relationships(relationship_df)
reports = read_indexer_reports(report_df, community_df, COMMUNITY_LEVEL)
text_units = read_indexer_text_units(text_unit_df)

description_embedding_store = create_vector_store(
    config=VectorStoreConfig(type=VectorStoreType.LanceDB, db_uri=LANCEDB_URI),
    index_schema=IndexSchema(index_name="entity_description"),
)
description_embedding_store.connect()

# ================= 2. 初始化模型与 Tokenizer =================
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

# ================= 3. 构建 DRIFT 上下文与搜索引擎 =================
async def main():
    from openai import AsyncOpenAI

    async_client = AsyncOpenAI(
        api_key=os.getenv("BAAI_API_KEY"),
        base_url=os.getenv("BAAI_BASE_URL"),  # https://api.siliconflow.cn/v1
    )

    for report in reports:
        if getattr(report, "full_content_embedding", None) is None:
            text_to_embed = (
                    getattr(report, "full_content", None)
                    or getattr(report, "summary", None)
                    or ""
            )
            if text_to_embed:
                emb_resp = await async_client.embeddings.create(
                    model=os.getenv("EMBED_MODEL"),  # BAAI/bge-m3
                    input=text_to_embed,
                )
                report.full_content_embedding = emb_resp.data[0].embedding

    # 2. 构建 DRIFT 上下文与搜索引擎
    drift_config = DRIFTSearchConfig(
        concurrency=2,
        drift_k_followups=3,
        n_depth=1,
        primer_folds=2,
        primer_llm_max_tokens=4000,
        data_max_tokens=6000,
        local_search_text_unit_prop=0.5,
        local_search_community_prop=0.2,
        local_search_top_k_mapped_entities=5,
        local_search_top_k_relationships=5,
        local_search_max_data_tokens=6000,
    )
    context_builder = DRIFTSearchContextBuilder(
        model=chat_model,
        text_embedder=text_embedder,
        entities=entities,
        relationships=relationships,
        reports=reports,
        text_units=text_units,
        entity_text_embeddings=description_embedding_store,
        embedding_vectorstore_key=EntityVectorStoreKey.ID,
        tokenizer=tokenizer,
        config=drift_config,
    )

    search_engine = DRIFTSearch(
        model=chat_model,
        context_builder=context_builder,
        tokenizer=tokenizer,
    )

    print("====欢迎使用 DRIFT 智能检索系统====")
    while True:
        question = input("请输入问题（输入 'quit' 退出）：")
        if question.lower() in ["quit", "exit"]:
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
