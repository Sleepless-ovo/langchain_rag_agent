"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/5 14:42
@Desc    : 
@Version : 1.0
"""

import uuid
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams
from langchain_core.documents import Document
import json
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
load_dotenv(override=True)

embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)

def format_list(items:list)->str:
    if not items:
        return ""
    return "、".join([str(item).strip() for item in items])
def load_and_split_medical_json(data_path):

    #分块后的文章列表
    valid_docs=[]
    doc_ids=[]
    with open(data_path,"r",encoding="utf-8") as fp:
        #加载数据
        for line_idx,line in enumerate(tqdm(fp,desc="加载医疗知识数据集",unit=" 行")):
            line=line.strip()
            if not line:
                continue

            data=json.loads(line)
            disease=data.get("name","")

            if not disease:
                continue
            oid=data.get("_id",{}).get("$oid",f"{line_idx}")
            category_str=format_list(data.get("category",[]))
            department_str=format_list(data.get("cure_department",[]))
            yibao=data.get("yibao_status","未知")

            sections=[
                (
                    "overview",
                    f"【疾病名称】{disease}\n"
                    f"【所属科室】{department_str}(分类：{category_str})\n"
                    f"【疾病简介】{data.get("desc","")}\n"
                    f"【典型症状】{format_list(data.get("symptom",[]))}\n"
                    f"【并发症】{format_list(data.get("acompany",[]))}\n"
                    f"【检查项目】{format_list(data.get("check",[]))}\n"
                    f"【传染性】{data.get("get_way","未知")}"
                    f"【患病比例】{data.get("get_prob","未知")}"
                    f"【易感人群】{data.get("easy_get","未知")}"
                ),
                (
                    "cause",
                    f"【疾病名称】{disease}\n"
                    f"【病因与发病机制】{data.get("cause","")}"
                ),
                (
                    "treatment",
                    f"【疾病名称】{disease}\n"
                    f"【治疗方式】{format_list(data.get("cure_way",[]))}(周期：{data.get("cure_lasttime","")},治愈率：{data.get("cured_prob","未知")},医保：{yibao}\n)"
                    f"【治疗费用】{data.get("cost_money","未知")}\n"
                    f"【常用药物】{format_list(data.get("common_drug",[]))}\n"
                    f"【推荐药物】{format_list(data.get("recommand_drug",[]))}\n"
                    f"【预防措施】{data.get("prevent","")}\n"

                ),
                (
                    "diet",
                    f"【疾病名称】{disease}\n"
                    f"【宜吃食物】{format_list(data.get("do_eat",[]))}\n"
                    f"【忌吃食物】{format_list(data.get("not_eat",[]))}\n"
                    f"【推荐吃食物】{format_list(data.get("recommand_eat", []))}\n"

                )
            ]
            text_splitter=RecursiveCharacterTextSplitter(
                chunk_size=600,
                chunk_overlap=80,
                separators=["\n\n","\n","。","，","？","！"]
            )
            chunk_seq=0
            for sec_type,sec_text in sections:
                sub_texts=text_splitter.split_text(sec_text)  #分块
                #防止分块后，丢失主语
                for sub_text in sub_texts:
                    if not sub_text.startswith("【疾病名称】"):
                        sub_text = f"【疾病名称】{disease}\n" + sub_text  #在分块前，添加疾病名称，防止分块后，丢失主语

                    doc_id=f"medical_{oid}_{chunk_seq}"
                    metadata={
                        "doc_id": doc_id,
                        "disease_name": disease,
                        "section": sec_type,
                        "department": department_str,
                        "yibao_status": yibao
                    }
                    valid_docs.append(Document(page_content=sub_text,metadata=metadata))
                    print("===========")
                    print(f"分块后的文档内容：{sub_text}")
                    print("===========")
                    doc_ids.append(doc_id)
                    chunk_seq+=1
    return valid_docs,doc_ids

if __name__ == '__main__':
    data_path="data/medical.json"
    collection_name="medical_knowledge"
    valid_docs,doc_ids=load_and_split_medical_json(data_path)
    print(f"数据分块完成，总共分成了{len(valid_docs)}个文档")

    qdrant_uri="http://localhost:6333"
    qdrant_client=QdrantClient(url=qdrant_uri)
    # 如果集合存在，先删除
    if qdrant_client.collection_exists(collection_name=collection_name):
        qdrant_client.delete_collection(collection_name=collection_name)

    # 通过一个测试文本，获取向量维度大小
    test_vector= embedding_model.embed_query("测试文本")
    vector_size = len(test_vector)
    print(f"向量维度：{vector_size}")
    # 创建集合
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
        hnsw_config=models.HnswConfigDiff(
            m=10,
            ef_construct=200
        )
    )
    # 创建qdrant payload索引, 方便过滤元数据
    payload_index_fields = {
        "metadata_source": models.PayloadSchemaType.KEYWORD, # 字符串精确匹配
        "metadata.category": models.PayloadSchemaType.KEYWORD,
    }
    for field_name,schema in payload_index_fields.items():
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=schema,
        )

    vector_store=QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embedding_model,
    )
    # 将自定义的doc_ids转换为Qdrant的UUID格式
    qdrant_uuids=[
        str(uuid.uuid5(uuid.NAMESPACE_DNS,doc_id)) for doc_id in doc_ids
    ]

    batch_size=1000
    for i in tqdm(range(0,len(valid_docs),batch_size),desc="Qdrant向量入库"):
        vector_store.add_documents(
            documents=valid_docs[i:i+batch_size],
            ids=qdrant_uuids[i:i+batch_size],
        )
    print("向量入库完成")
    print("向量入库数量", qdrant_client.count(collection_name=collection_name).count)
