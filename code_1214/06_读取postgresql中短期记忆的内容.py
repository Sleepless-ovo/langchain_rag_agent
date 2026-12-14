"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/14 14:45
@Desc    : 
@Version : 1.0
"""

from langgraph.checkpoint.postgres import PostgresSaver
import os
from dotenv import load_dotenv
load_dotenv(override=True)

config={"configurable":{"thread_id":"1"}}
DB_URI=os.getenv("DB_URI")
with PostgresSaver.from_conn_string(DB_URI) as short_memory:
    checkpoint_tuple=short_memory.get_tuple(config)

    # print(checkpoint_tuple)

    result=checkpoint_tuple.checkpoint["channel_values"]["messages"]
    print(result)
