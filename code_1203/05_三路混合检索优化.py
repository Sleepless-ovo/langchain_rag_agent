from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
import jieba  # 中文分词库
from langchain_core.runnables import RunnableParallel,RunnableLambda,RunnablePassthrough
load_dotenv(override=True)

embedding_model = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    base_url=os.getenv("BAAI_BASE_URL"),
    chunk_size=10,
    check_embedding_ctx_length=False,  # 长文本检查
)
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("AGNES_API_KEY"),
    base_url=os.getenv("AGNES_BASE_URL"),
)

index=Chroma(
    persist_directory="vector_store/yiliao_siliconflow_bge_m3",
    embedding_function=embedding_model,
)
#向量相似度检索   稠密检索
# retriever=index.as_retriever(search_type="similarity",search_kwargs={"k":3})
# all_texts=index.get(include=['documents',"metadatas"]) #获取所有文档
# # print(all_texts)
# all_documents=[Document(page_content=text,metadata=meta) for text,meta in zip(all_texts['documents'],all_texts['metadatas'])]  #将文档转换为Document对象

def get_all_documents(vector_store, batch_size=500):
    """分页获取 Chroma 中的所有文档，避免 too many SQL variables"""
    all_documents = []
    offset = 0
    while True:
        batch = vector_store.get(
            include=["documents", "metadatas"],
            limit=batch_size,
            offset=offset,
        )
        # batch["documents"] 是列表，可能为空（说明已经取完）
        if not batch["documents"]:
            break
        for text, meta in zip(batch["documents"], batch["metadatas"]):
            all_documents.append(Document(page_content=text, metadata=meta or {}))
        offset += len(batch["documents"])
    return all_documents

all_documents = get_all_documents(index)

stopwords=["他们","她们","它们","，","。","！","？","（","）","【","】","《","》","请问","这个","那个"]
def jieba_process(text:str)->str:
    return [word for word in jieba.lcut(text) if word not in stopwords and len(word)>1]
bm25retriever=BM25Retriever.from_documents(
    all_documents,
    preprocess_func=jieba_process
)
bm25retriever.k=10  #设置检索结果数量
similarityretriever=index.as_retriever(search_type="similarity",search_kwargs={"k":10})

STOP_WORDS=[
    "严重","什么","可能","缓解","感觉","怎么回事"
]

def extract_medical_keywords(question):
    #1、分词
    words = jieba.lcut(question)
    sett=set() #去重
    result=[] #返回的结果
    #2、过滤通用词
    for word in words:
        word = word.strip() #去掉首尾空格
        if word not in  STOP_WORDS and word not in sett and len(word)>=2:  #判断word 不是停用词，不重复(不能再集合中)，长度大于等于2
            sett.add(word)
            result.append(word)
    return result
import py2neo
graph = py2neo.Graph("bolt://localhost:7687",auth=("neo4j","jsl011127"))

from collections import defaultdict
from langchain_core.documents import Document

relation_map = {
    "recommeded_drugs": "推荐药物",
    "has_symptom": "典型症状",
    "not_eat": "忌吃食物",
    "doeat": "宜吃食物"
}

def retrieve_from_graph(question: str):
    # 1. 抽取实体关键词
    keywords = extract_medical_keywords(question)
    if not keywords:
        return []

    # 按疾病名称聚合所有关联信息: {disease_name: {"has_symptom": set(), "recommeded_drugs": set(), ...}}
    disease_agg = defaultdict(lambda: defaultdict(set))
    # 记录命中的触发词，存入 metadata 方便排查
    disease_keywords = defaultdict(set)
    # 严格去重集合，防止重复处理相同的 (疾病, 关系, 尾实体) 三元组
    seen = set()

    for word in keywords:
        # 2. 1跳查询：直接匹配实体（包括用户直接问疾病、药品、食物或症状）
        # 增加 ORDER BY size(h.name) 优先匹配名称更精准的节点，避免随机截断
        cql01 = """
        MATCH (h)-[r]->(t)
        WHERE h.name CONTAINS $word OR t.name CONTAINS $word
        RETURN labels(h)[0] AS head_type, h.name AS head_name,
               type(r) AS relation,
               labels(t)[0] AS tail_type, t.name AS tail_name
        ORDER BY size(h.name) ASC
        LIMIT 30
        """
        results_1hop = graph.run(cql01, parameters={"word": word})
        for res in results_1hop:
            head = res["head_name"]
            head_type = res["head_type"]
            tail = res["tail_name"]
            relation = res["relation"]

            # 你的图谱中所有关系的起点均为【疾病】
            if head_type == "疾病" and head and tail:
                triple_key = (head, relation, tail)
                if triple_key not in seen:
                    seen.add(triple_key)
                    disease_agg[head][relation].add(tail)
                    disease_keywords[head].add(word)

        # 3. 2跳查询：症状 -> 疾病 -> 用药/宜吃/忌吃
        cql02 = """
        MATCH (s:症状)<-[:has_symptom]-(d:疾病)-[r]->(t)
        WHERE s.name CONTAINS $word AND type(r) IN ["recommeded_drugs", "not_eat", "doeat"]
        RETURN s.name AS symptom, d.name AS disease,
               type(r) AS relation, t.name AS tail_name
        ORDER BY size(s.name) ASC, size(d.name) ASC
        LIMIT 30
        """
        results_2hop = graph.run(cql02, parameters={"word": word})
        for res in results_2hop:
            symptom = res["symptom"]
            disease = res["disease"]
            relation = res["relation"]
            tail = res["tail_name"]

            if disease and tail:
                # 顺便把命中的症状也补进该疾病的典型症状集合中
                if symptom:
                    sym_key = (disease, "has_symptom", symptom)
                    if sym_key not in seen:
                        seen.add(sym_key)
                        disease_agg[disease]["has_symptom"].add(symptom)

                rel_key = (disease, relation, tail)
                if rel_key not in seen:
                    seen.add(rel_key)
                    disease_agg[disease][relation].add(tail)
                    disease_keywords[disease].add(word)

    # 4. 按疾病组装成与向量库风格一致的结构化卡片
    graph_context = []
    # 按照命中的关系丰富度降序排列，信息越全的疾病卡片排在越前面
    sorted_diseases = sorted(
        disease_agg.items(),
        key=lambda item: sum(len(v) for v in item[1].values()),
        reverse=True
    )

    for disease, rel_dict in sorted_diseases:
        card_lines = [f"【知识图谱】疾病名称：{disease}"]

        # 按固定临床阅读顺序拼接字段
        field_order = ["has_symptom", "recommeded_drugs", "doeat", "not_eat"]
        for rel_type in field_order:
            items = sorted(rel_dict.get(rel_type, []))
            if items:
                label = relation_map.get(rel_type, rel_type)
                card_lines.append(f"【{label}】{'、'.join(items)}")

        # 兜底处理未来可能新增的其他关系类型
        for rel_type, items in rel_dict.items():
            if rel_type not in field_order and items:
                label = relation_map.get(rel_type, rel_type)
                card_lines.append(f"【{label}】{'、'.join(sorted(items))}")

        card_text = "\n".join(card_lines)
        graph_context.append(
            Document(
                page_content=card_text,
                metadata={
                    "source": "graph_aggregated",
                    "disease_name": disease,
                    "keywords": list(disease_keywords[disease]),
                },
            )
        )

    return graph_context[:15]





# 融合排序函数
def reciprocal_rank_fusion(result:dict,k=60,top_n=20):
    print("===各路检索结果===")

    source_name_map={
        "vector":"向量检索结果：",
        "bm25":"BM25检索结果：",
        "graph":"图检索结果："
    }

    for source,docs in result.items():
        source_name=source_name_map.get(source,"未知来源")
        print(f"{source_name}召回了{len(docs)}条文档")
        for i,doc in enumerate(docs):
            print(f"{source_name}{i+1}. {doc.page_content}")  #检索的内容
    #rrf融合排序
    doc_scores={}
    doc_map={}
    weigths={"vector":0.2,"bm25":0.4,"graph":0.4}
    for source,docs in result.items():
        weight=weigths.get(source,0)
        for rank,doc in enumerate(docs):
            content=doc.page_content
            doc_map[content]=doc
            # 计算rrf分数
            doc_scores[content]=doc_scores.get(content,0) + weight*(1/(rank+k))
    # print("===rrf分数===")
    # print(f"doc_scores大小为:{len(doc_scores)}")
    # print(doc_scores)
    #排序
    sorted_contents=sorted(doc_scores.keys(),key=lambda x:doc_scores[x],reverse=True)
    rrf_result=[doc_map[c] for c in sorted_contents[:top_n]]
    print(f"融合排序后总共召回了{len(rrf_result)}条文档")
    print("===融合排序结果===")
    for i,doc in enumerate(rrf_result):
        print('+'*20)
        print(f"第{i+1}条文档: {doc.page_content}")
    return rrf_result

import requests
def reranker(inputs: dict, top_n=20, score_threshold: float = 0.1):
    query = inputs["query"]
    docs = inputs["docs"]

    if not docs:
        return []
    reranker_url = r"https://api.siliconflow.cn/v1/rerank"
    api_key = os.getenv("BAAI_API_KEY")
    payload = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": query,
        "documents": [doc.page_content for doc in docs],
        "top_n": top_n,
        "return_documents": False,  # 返回的时 index 和 score
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(reranker_url, json=payload, headers=headers, timeout=10)
    response.raise_for_status()
    results = response.json().get("results", [])

    print("===reranker精排打分详情===")
    #
    rerank_docs = []
    for item in results:
        idx = item["index"]
        score = item["relevance_score"]
        doc = docs[idx]  # 从原始文档列表中获取文档
        print(f"[精排得分如下：{score:.4f}] {doc.page_content}")
        # 过滤低分文档
        if score > score_threshold:
            doc.metadata["rerank_score"] = score
            rerank_docs.append(doc)
    return rerank_docs
#混合检索
parallel_retriever=RunnableParallel(
    vector=(lambda x:x["query"])|similarityretriever,
    bm25=(lambda x:x["query"])|bm25retriever,
    graph=(lambda x:x["query"])| RunnableLambda(retrieve_from_graph)
)

final_retriever=(
    RunnablePassthrough.assign(docs=parallel_retriever | RunnableLambda(reciprocal_rank_fusion)) # 融合排序(rrf 粗排序) )
    | RunnableLambda(reranker)  # 精排排序
)

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import SystemMessage

store = {}

# 获取记忆
def get_session_history(session_id: str):
    if session_id not in store:  # 如果会话的记忆不存在
        history = InMemoryChatMessageHistory()
        #添加系统提示词
        history.add_message(SystemMessage("""
            你是一个严谨的医疗专家。请基于提供的【综合检索结果】，回答用户的问题。
            【回答要求】
            1、如果检索的内容，包含用户问题，请整理成条理清晰、易于理解的语言回答。
            2、如果检索的内容，不包含用户问题，请结合自身的医学知识进行回答，必须明确告知用户:"该部分建议基于AI的医学知识进行补充"。
            3、在回答的末尾，添加温馨提示:"本建议仅供参考，不能代替专业医生的诊断"。
            """))
        store[session_id] = history

    return store[session_id]

# 查看改写后的问题
def look_rewrited_query(rewrited_query):
    print("=====改写后的问题如下====")
    print(rewrited_query)
    return rewrited_query
rewrite_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","你是一个医疗查询优化助手。请结合用户的历史记录和用户最新问题，将其改写为一个独立、完整且语义清晰的检索查询词，用于检索相关的内容"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}"),
    ]
)
# 第一个问题时，对问题进行精简
rewrite_first_query_prompt=ChatPromptTemplate.from_messages([
    ("system","你是一个医疗检索词优化助手。请提取用户口语化问题中的医疗诉求和专业术语，去除无关的生活背景描述，输出一句精简的检索词(不超过30个字)"),
    ("human", "{query}")
]
)
# 问题改写(通过大模型进行问题改下)
def rewrite_question(input_dict):
    history=input_dict["history"]

    # if not history:  # 如果记忆为空，不进行改写  直接输出原始问题
    #     return look_rewrited_query(input_dict["query"])
    if len(history)==1:  #第一个问题时  记忆中，只有系统提示词时，说明记忆中没有用户历史消息，直接输出原始问题
        query=input_dict["query"]
        if len(query)<10:  # 如果问题长度小于10，不改写
            return look_rewrited_query(query)
        fist_query_rewite_chain=rewrite_first_query_prompt | llm | StrOutputParser() | RunnableLambda(look_rewrited_query)
        return fist_query_rewite_chain.invoke(input_dict)
    # 进行改写
    rewrite_chain=rewrite_prompt | llm | StrOutputParser() | RunnableLambda(look_rewrited_query)

    return rewrite_chain.invoke(input_dict)
#将问题改写函数 封装成一个链
rewrite_chain=RunnableLambda(rewrite_question)

# 提示词中包括
prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         " 你是一个民法典专家，擅长检索内容并回答用户问题。如果用户的问题和检索内容相关，根据检索内容回答；如果用户的问题和检索内容不相关，请直接回答。检索内容:{context}"),
        MessagesPlaceholder(variable_name="history"),  # 加入记忆的内容
        ("human", "{query}"),
    ]
)

# 查看检索内容,并将检索到的内容拼接成一个字符串
def look_retrieved_content(docs):
    print("=====检索到的内容如下====")
    for i, doc in enumerate(docs):
        print(f"第{i + 1}条检索结果为：{doc.page_content}")

    return "\n".join(doc.page_content for doc in docs)

# 在链条中加入  history
rag_chain = (
        {
            "query": lambda x: x["query"],
            "history": lambda x: x["history"],
            "context": rewrite_chain |{"query":RunnablePassthrough()} | final_retriever | RunnableLambda(look_retrieved_content)
            # 将检索到的内容，拼接成一个字符串  (检索到的上下文)
        }
        | prompt   #增强
        | llm   #大模型生成
        | StrOutputParser()  # 将大模型的得到的内容，解析成字符串
)
# 带记忆的rag
rag_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="query",  # 问题
    history_messages_key="history"  # 记忆
)

print("====医疗专家====")
while True:

    input_text = input("请输入你的问题：")
    if input_text == "退出":
        break

    result = rag_with_history.stream({  # 会自动的将记忆加入
        "query": input_text,
    },
        config={"configurable": {"session_id": "001"}}
    )
    print("医疗专家回答如下:")
    for chunk in result:
        print(chunk, end="", flush=True)
    print()

    # #查看记忆
    # print("=====当前的记忆如下====")
    # print(store["001"].messages)




# 高空抛物砸坏了我的车，该怎么处理？
# 如果没有找到责任主体该怎么处理？