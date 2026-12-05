"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/2 16:52
@Desc    : 
@Version : 1.0
"""


#1、从数据中抽取实体和关系
#抽取4类实体
#1、疾病
#2、症状
#3、药物
#4、食物

#建立4类关系
#1、疾病  有    症状
#2、疾病  推荐吃 药物
#3、疾病  推荐吃 食物
#4、疾病  不推荐吃 食物

from py2neo import Graph,Node,Relationship,RelationshipMatcher
import json
from tqdm import tqdm #进度条
class MedicalExtractor:
    def __init__(self):
        self.graph=Graph("bolt://localhost:7687",auth=("neo4j","jsl011127"))
        self.graph.delete_all()#清空数据库

        #抽取实体和关系
        self.diseases=[] #疾病
        self.symptoms=[] #症状
        self.drugs=[] #药物
        self.foods=[] #食物

        #建立关系
        self.has_symptoms=[]
        self.recommeded_drugs=[]
        self.doeat=[]
        self.not_eat=[]
    def extract_triple(self,data_path):
        with open(data_path,"r",encoding="utf-8") as fp:
            for line in tqdm(fp,desc="抽取实体和关系",unit="line"):
                data_json=json.loads(line)
                # print(data_json)

                #1、抽取疾病
                disease=data_json['name']
                self.diseases.append(disease)

                #2、抽取症状 并建立 疾病--症状 关系
                if "symptom" in data_json:
                    symptom=data_json['symptom']
                    self.symptoms.extend(symptom)
                    self.has_symptoms.extend(
                        [[disease,"has_symptom",d] for d in symptom]
                        )
                #3、抽取药物 并建立 疾病--药物 关系
                if "recommand_drug" in data_json:
                    drug=data_json["recommand_drug"]
                    self.drugs.extend(drug)
                    self.recommeded_drugs.extend(
                        [[disease,"recommeded_drugs",d] for d in drug]
                    )
                #4、忌吃食物 并建立 疾病--忌吃食物 关系
                if "not_eat" in data_json:
                    not_eat=data_json["not_eat"]
                    self.foods.extend(not_eat)
                    self.not_eat.extend(
                        [[disease,"not_eat",d] for d in not_eat]
                    )
                #5、推荐吃的食物 并建立 疾病--推荐吃食物 关系
                if "recommand_eat" in data_json:
                    eat=data_json["recommand_eat"]
                    self.foods.extend(eat)
                    self.doeat.extend(
                        [[disease,"doeat",d] for d in eat]
                    )
        # #1、将实体写入数据库
        # """ merge (n:{entity_type} {name:e})"""
        #
        # #2、将关系写入数据库
        # """
        # match (h:{head_type} {{name:e.head}},(t:{tail_type} {{name:e.tail}})):
        # merger (h)-[r:rel_type]->(t)"""

    def write_nodes_batch(self, entity_list, entity_type, batch_size=2000):
        print(f"📥 批量写入 {entity_type} 实体...")
        # 批量写入节点
        unique_entities = list(set(entity_list))  # 去重
        total_entities = len(unique_entities)

        for i in tqdm(range(0, total_entities, batch_size), desc=f"写入{entity_type}", ncols=80):
            batch = unique_entities[i:i + batch_size]

            cql = f"""
                UNWIND $batch AS e
                MERGE (n:{entity_type} {{name:e}})
            """
            try:
                self.graph.run(cql, batch=batch)
            except Exception as e:
                print(f"❌ {entity_type} 写入失败: {e}")

    def write_edges_batch(self, triples, head_type, tail_type, batch_size=2000):
        if not triples:
            return

        rel_type = triples[0][1]
        print(f"🔗 批量写入 {rel_type} 关系...")

        # 修复去重Bug并正确应用 unique_triples 切片
        unique_triples = list(set(tuple(t) for t in triples))
        total_triples = len(unique_triples)

        for i in tqdm(range(0, total_triples, batch_size), desc=f"写入{rel_type}", ncols=80):
            batch = [{"head": t[0], "tail": t[2]} for t in unique_triples[i:i + batch_size]]

            cql = f"""
                UNWIND $batch AS e
                MATCH (h:{head_type} {{name:e.head}}),(t:{tail_type} {{name:e.tail}})
                MERGE (h)-[r:{rel_type}]->(t)
            """
            try:
                self.graph.run(cql, batch=batch)
            except Exception as e:
                print(f"❌ 关系写入失败: {e}")

    def write_entity(self):
        self.write_nodes_batch(self.diseases, "疾病")
        self.write_nodes_batch(self.symptoms, "症状")
        self.write_nodes_batch(self.drugs, "药品")
        self.write_nodes_batch(self.foods, "食物")

    def write_relation(self):
        # 增加空列表判断
        if self.has_symptoms: self.write_edges_batch(self.has_symptoms, "疾病", "症状")
        if self.recommeded_drugs: self.write_edges_batch(self.recommeded_drugs, "疾病", "药品")
        if self.doeat: self.write_edges_batch(self.doeat, "疾病", "食物")
        if self.not_eat: self.write_edges_batch(self.not_eat, "疾病", "食物")




if __name__ == '__main__':
    data_path=r"data/medical.json"
    medical_extractor=MedicalExtractor()
    medical_extractor.extract_triple(data_path)

    medical_extractor.write_entity()
    medical_extractor.write_relation()



