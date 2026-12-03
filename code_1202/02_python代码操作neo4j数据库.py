"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/2 15:45
@Desc    : 
@Version : 1.0
"""

# 1.连接neo4j数据库
# 2.直接使用cypher语句查询 / 使用py2neo中的Graph类
from py2neo import Graph

graph = Graph('bolt://localhost:7687/', auth=('neo4j', 'jsl011127'))
print(graph)

# 3.执行cypher语句
# cypher = """
#     create (:Person{name:'张三'})
#     create (:Person{name:'李四'})
# """
# graph.run(cypher)

# 查询所有节点
# cypher = """
#     match (n)
#     return n
# """
# result = graph.run(cypher)
# for item in result:
#     print(item)

# cypher = """
#     match (a:Person {name:'张三'}),(b:Person {name:'李四'})
#     create (a)-[:朋友]->(b)
#     create (a)<-[:朋友]-(b)
# """
# graph.run(cypher)
#
# cypher = """
#     match ()-[r]->()
#     return r
# """
# result = graph.run(cypher)
# for item in result:
#     print(item)

# 通过py2neo中的Node类操作neo4j数据库
from py2neo import Node, Relationship, NodeMatch, RelationshipMatch, NodeMatcher

# node1 = Node('Dog', name='旺财',breed='金毛',age=10)
# node2 = Node('Dog', name='来福',breed='柴犬',age=15)
#
# graph.create(node1)
# graph.create(node2)

matcher = NodeMatcher(graph)
# for node in list(matcher.match()):
#     print(node)

node01 = matcher.match(name='旺财').first()
# print(node01)
node02 = matcher.match(name='李四').first()
relationship01 = Relationship(node01,"主人", node02, since="2023-12-01")
relationship02 = Relationship(node02,"宠物", node01, since="2023-12-01")
graph.create(relationship01)
graph.create(relationship02)

# matcher=RelationshipMatcher(graph)
# for relationship in list(matcher.match()):
#     print(relationship)

graph.delete_all()#清空数据库