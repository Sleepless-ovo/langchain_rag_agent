"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 14:30
@Desc    : 
@Version : 1.0
"""

from fastmcp import FastMCP
import requests
import os
from dotenv import load_dotenv
load_dotenv(override=True)

mcp = FastMCP()

@mcp.tool
def get_weather_mcp_self(city:str)->str:
    """
    查询城市的天气
    :param city: 城市名称
    :return: 天气信息
    """
    # 调用天气查询api
    url = f"https://api.seniverse.com/v3/weather/daily.json"
    params = {
        "location": city,
        "key":os.getenv("ZHIXIN_API_KEY")
    }
    result = requests.post(url=url, params=params)
    day = result.json()["results"][0]["daily"][0]["text_day"]
    night = result.json()["results"][0]["daily"][0]["text_night"]
    high = result.json()["results"][0]["daily"][0]["high"]
    low = result.json()["results"][0]["daily"][0]["low"]
    # print(f"{city}天气情况如下：白天：{day},夜晚：{night},最高气温{high}°C,最低气温{low}°C")
    return f"{city}天气情况如下：白天：{day},夜晚：{night},最高气温{high}°C,最低气温{low}°C"

# get_weather("北京")
if __name__ == "__main__":
    mcp.run(transport="http",port=8005,host="127.0.0.1")