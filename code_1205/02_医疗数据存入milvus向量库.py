
from langchain_milvus import Milvus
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

    milvus_uri="http://localhost:19530"
    vector_store=Milvus(
        embedding_function=embedding_model,
        collection_name=collection_name,
        connection_args={"uri":milvus_uri},
        drop_old=True,#如果集合已存在，是否删除旧数据
        auto_id=False,#使用自定义ID
        index_params={
            "index_type":"HNSW",
            "metric_type":"L2",
            "params":{
                "M":10,
                "efConstruction":200,
                "ef":200,
            }
        }
    )
    batch_size=1000
    for i in tqdm(range(0,len(valid_docs),batch_size),desc="Milvus向量入库"):
        vector_store.add_documents(
            documents=valid_docs[i:i+batch_size],
            ids=doc_ids[i:i+batch_size],
        )
    print("向量入库完成")
    # 用 query(count(*)) 获取准确的存活实体数
    count_result = vector_store.client.query(
        collection_name=collection_name,
        filter="",  # 空字符串表示不附加额外的标量过滤条件
        output_fields=["count(*)"],
        consistency_level="Strong"  # 关键：确保所有已写入的数据对本次查询可见
    )
    actual_live_count = count_result[0]["count(*)"]
    print(f"实际存活的向量数: {actual_live_count}")



