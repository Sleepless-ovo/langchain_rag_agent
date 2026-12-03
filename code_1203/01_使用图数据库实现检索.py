"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/3 14:37
@Desc    : 
@Version : 1.0
"""

#rag

#问题
#百日咳有什么症状？该吃什么药？
#头疼该吃什么药？可能是什么病？
#百日咳能不吃 土豆

#图检索的流程
#问题--->(抽取实体和关系)--->查询图数据库(match)--->返回结果 --->(问题+结果) llm
import jieba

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

relation_map={
    "recommeded_drugs":"推荐吃的药",
    "has_symptom":"症状包括",
    "not_eat":"绝对忌口",
    "doeat":"建议吃"
}
def retrieve_from_graph(question):
    #1、抽取实体
    keywords=extract_medical_keywords(question)
    print(keywords)
    #2、查询图数据库
    graph_context=[]  #图搜索到的上下文
    for word in keywords:
        cql="""
        match (h)-[r]->(t)  
        where h.name contains $word or t.name contains $word
        return labels(h)[0] as head_type,h.name as head_name,type(r) as relation,labels(t)[0] as tail_type,t.name as tail_name
        limit 50
        """
        results=graph.run(cql,parameters={'word':word})
        if results:
            for res in results:
                head=res["head_name"]
                tail=res["tail_name"]
                relation=res["relation"]
                #将关系映射为中文
                rel_zh=relation_map[relation]
                #组装成一个句子
                sentence=f"关于{head},{rel_zh}:{tail}"
                if sentence not in graph_context:
                    graph_context.append(sentence)
                # print(sentence)
    if not graph_context:
        return "在图谱中没有找到相关的信息"
    finla_context="知识图谱中检索到的信息如下:\n"+"\n".join(graph_context)
    print(finla_context)
    return finla_context

if __name__ == '__main__':
    question="百日咳有什么症状？该吃什么药？"
    # question = "布洛芬治什么病？"
    retrieve_from_graph(question)
