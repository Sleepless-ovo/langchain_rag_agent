"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/3 11:36
@Desc    : 
@Version : 1.0
"""

# rag

##问题
##百日咳有什么症状？该吃什么药？
##头疼该吃什么药？可能是什么病？
##百日咳能不能吃土豆


# 图检索的流程
###问题-->（抽取实体和关系）-->（查询数据库）-->（返回结果）--->(问题+结果)
import os
from dotenv import load_dotenv
load_dotenv(override=True)
import jieba
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate


prompt = PromptTemplate(
    input_variables=["question","context"],
    template="""
    你是一个专业的医疗助手，请基于一下提供的 【知识图谱检索结果】，回答用户问题。
    【知识图谱检索结果】：{context}
    【用户问题】：{question}
    【回答要求】：
    1，如果图谱检索结果包含用户问题，请整理成条理清晰，易于理解的预测结果。
    2，如果图谱检索结果不包含用户问题，请结合自身知识，回答用户问题，但是必须告诉用户“该部分建议由AI自身医疗知识生成”。
    3.在回答末尾，务必提醒用户“本建议仅供参考，不能代替专业医生的诊断”。
    """
)
llm=ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("AGNES_API_KEY"),
    base_url=os.getenv("AGNES_BASE_URL"),
)

STOP_WORDS = [
    "严重", "什么", "可能", "缓解", "感觉", "怎么回事"
]

def extract_medical_keywords(question):
    # 1.分词
    words = jieba.lcut(question)
    sett = set()  ##去重  集合去重
    result = []  ###返回结果
    # 2.过滤停用词
    for word in words:
        word = word.strip()  ####去除首位空格
        if word not in STOP_WORDS and word not in sett and len(word) >= 2:  ###判断word 不是停用词，不重复（不能再集合中），长度大于等于2个字符
            sett.add(word)
            result.append(word)
    return result


import py2neo

graph = py2neo.Graph("bolt://localhost:7687", auth=("neo4j", "jsl011127"))

relation_map = {
    "recommeded_drugs": "推荐药品",
    "has_symptom": "症状包括",
    "not_eat": "忌口",
    "doeat": "推荐吃"
}


def retrieve_from_graph(question):
    # 1.抽取实体
    keywords = extract_medical_keywords(question)
    print(keywords)

    # 2.查询图数据库
    graph_context = []  ###图搜索到的上下文
    for word in keywords:
        cql = """
        match(h)-[r]->(t)
        where h.name = $word or t.name = $word

        return labels(h)[0] as head_type,h.name as head_name,type(r) as relation,labels(t)[0] as tail_type,t.name as tail_name
        limit 50
        """

        #2.多跳   以症状---> 疾病 ---> 其他

        cql02 = """
            match (s:症状) <-[:has_symptom]-(d:疾病) -[r]->(t)
            where s.name = $word and type(r) in ["recommeded_drugs","not_eat","doeat"]
            return s.name as symptom,d.name as disease,type(r) as relation,t.name as tail_name
            limit 50
        """


        results = graph.run(cql, parameters={"word": word})
        if results:
            for res in results:
                head = res["head_name"]
                tail = res["tail_name"]
                relation = res["relation"]

                ###将关系映射为中文
                rel_zh = relation_map[relation]

                # 组装成一个句子
                sentence = f"关于{head}，{rel_zh}:{tail}"
                if sentence not in graph_context:
                    graph_context.append(sentence)
                # print(sentence)

        results = graph.run(cql02, parameters={"word": word})
        if results:
            for res in results:
                symptom = res["symptom"]
                disease = res["disease"]
                tail = res["tail_name"]
                relation = res["relation"]

                ###将关系映射为中文
                rel_zh = relation_map[relation]

                # 组装成一个句子
                sentence = f"若出现{symptom}，可能指向{disease}，{rel_zh}:{tail}"
                if sentence not in graph_context:
                    graph_context.append(sentence)

    if not graph_context:
        return "没有找到相关的信息"
    final_context = "知识图谱中检索到的信息如下：\n".join(graph_context)
    print(final_context)
    return final_context

rag_chain=(
    {
        "question" : lambda x : x["question"],
        "context" : lambda x : retrieve_from_graph(x["question"])
    }
    | prompt | llm | StrOutputParser()
)

if __name__ == '__main__':
    # question = "百日咳有什么症状？该吃什么药？"
    # retrieve_from_graph(question)
    print("===医疗助手===")
    while True:
        input_text = input("请输入你的问题：")
        if input_text == "退出":
            break
        print("思考中...")
        print("回答如下：")
        result=rag_chain.stream({"question":input_text})
        for chunk in result:
            print(chunk,end="",flush=True)
