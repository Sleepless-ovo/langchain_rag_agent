"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/7 10:52
@Desc    : 
@Version : 1.0
"""

from dotenv import load_dotenv
load_dotenv(override=True)
import os
import requests

input_text = input("请输入查询的天气地点：")

url = "https://api.seniverse.com/v3/weather/daily.json"
params = {
    "key": os.getenv("ZHIXIN_API_KEY"),
    "location": input_text,
}

result = requests.post(url=url,params=params).json()
print(result)

day_weather_condition = result["results"][0]["daily"][0]["text_day"]
print(f"今天白天的天气是:{day_weather_condition}")
