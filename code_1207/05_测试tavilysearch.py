"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 14:49
@Desc    : 
@Version : 1.0
"""

# from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv(override=True)
#
# tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
# response = tavily_client.search("2026英雄联盟世界赛冠军?", max_results=1)
#
# print(response)

import requests

url = "https://api.tavily.com/search"
headers = {
    "Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}",
    "Content-Type": "application/json",
}
data = {
    "query": "2026英雄联盟世界赛冠军?",
    "max_results": 1,
}
response = requests.post(url,headers=headers,json=data)
print(response.json())
