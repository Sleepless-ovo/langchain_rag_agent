"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 15:36
@Desc    : 
@Version : 1.0
"""

from langgraph.store.memory import InMemoryStore

long_memory = InMemoryStore()
namespace=("user", "user_001", "profile")

# 存储姓名
long_memory.put(
    namespace,
    "姓名",
    {
        "value":"张三"
     }
)

# 存储爱好
long_memory.put(
    namespace,
    "爱好",
    {
        "value":["篮球", "足球"]
    }
)

name = long_memory.get(namespace,"姓名")
print(name.value)