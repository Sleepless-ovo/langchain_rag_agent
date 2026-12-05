"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/4 12:05
@Desc    : 
@Version : 1.0
"""

import pandas as pd
pd.set_option('display.max_colwidth', 100)
pd.set_option('display.width', 200)

# ---------- 文档 ----------
documents = pd.read_parquet("output/documents.parquet")
print("=" * 60)
print("DOCUMENTS", documents.shape)
print(documents.columns.tolist())
print(documents[['title', 'text']].head())

# ---------- 分块 ----------
units = pd.read_parquet("output/text_units.parquet")
print("=" * 60)
print("TEXT UNITS", units.shape)
print(units.columns.tolist())
for unit_id, text in zip(units["id"], units["text"]):
    print(f"[{unit_id[:8]}...] {text[:120]}")

# ---------- 实体 ----------
entities = pd.read_parquet("output/entities.parquet")
print("=" * 60)
print("ENTITIES", entities.shape)
print(entities.columns.tolist())
print(entities[["title", "type", "description"]].to_string(index=False))

print("\n-- 实体类型分布 --")
print(entities["type"].value_counts())

if "description_embedding" in entities.columns:
    print("\nembedding shape:", entities["description_embedding"].iloc[0].shape)
else:
    print("\n(no description_embedding column in parquet; vectors stored in LanceDB)")

# ---------- 关系 ----------
rels = pd.read_parquet("output/relationships.parquet")
print("=" * 60)
print("RELATIONSHIPS", rels.shape)
print(rels.columns.tolist())

show_cols = [c for c in ["source", "target", "description", "weight"] if c in rels.columns]
print(rels[show_cols].head(20).to_string(index=False))

# ---------- 社区报告 ----------
reports = pd.read_parquet("output/community_reports.parquet")
print("=" * 60)
print("COMMUNITY REPORTS", reports.shape)
print(reports.columns.tolist())
for _, r in reports.iterrows():
    print(f"\n[community {r['community']}] {r['title']}")
    print(f"  summary: {r['summary'][:200]}")
    print(f"  rating: {r.get('rank', 'N/A')}  size: {r.get('size', 'N/A')}")

# # 伪代码示例
# from graphrag.api import local_search, global_search
#
# result = local_search(
#     config=config,
#     query="《大数据时代》的作者是谁？这本书探讨了什么核心活动？"
# )
# print(result.response)