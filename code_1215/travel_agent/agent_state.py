"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/15 10:41
@Desc    : 
@Version : 1.0
"""

# 所有的节点  共享状态
from typing import TypedDict
from pydantic import BaseModel,Field

# 用户偏好信息
class Preferences(BaseModel):
    diet:str=Field(description="用户饮食偏好")
    place:str=Field(description="用户景点偏好")
    max_walk_distance:int | None=Field(default=None, description="用户最大步行距离")
    budget: float | None=Field(default=None, description="人均预算（元），用户未提及则为空")

# 天气信息
class WeatherResponse(BaseModel):
    day: str = Field(description="白天天气情况")
    night: str = Field(description="晚上天气情况")
    high: str = Field(description="最高气温")
    low: str = Field(description="最低气温")
    wind: str = Field(description="风向")
    scale: str = Field(description="风力")

# 景点信息(A2 输出)
class ScenicSpotCandidate(BaseModel):
    id: str = Field(description="景点 ID")
    location: str = Field(description="景点坐标")
    address: str = Field(description="景点地址")
    source: str = Field(description="景点来源")

# 美食与休息候选（A3 输出）
class MealCandidate(BaseModel):
    category: str = Field(description="类别：午饭 / 茶歇 / 休息")
    name: str = Field(description="店名或地点名")
    location: str = Field(description="坐标")
    address: str = Field(description="地址")
    price_per_person: str = Field(description="人均参考价，缺失时填 未知")
    source: str = Field(description="数据来源")

class State(TypedDict):
    query:str                             # 用户需求
    intent:str                            # 用户意图
    changes:dict                          # 用户变化字段
    prefs:Preferences                     # 用户偏好(Pydantic 对象)
    reply:str                             # 追问答复
    weather_info:WeatherResponse          # 天气信息
    candidates:list[ScenicSpotCandidate]  # 景点候选(A2 输出)
    meals: list[MealCandidate]            # 美食与休息候选（A3 输出）
    location: str | None
    date: str | None

class CollectResult(BaseModel):
    location: str | None = Field(default=None, description="出发或游览城市，用户本轮未提及则为空")
    date: str | None = Field(default=None, description="游览日期或时段，如'明天下午'，本轮未提及则为空")
    people: int | None = Field(default=None, description="人数，本轮未提及则为空")
    budget: float | None = Field(default=None, description="人均预算（元），本轮未提及则为空")
    prefs: str | None = Field(default=None, description="景点或饮食偏好，本轮未提及则为空")
    reply: str = Field(description="给用户的回复：信息齐全则简短确认，否则追问缺少的项")

def merge_trip(trip: dict, new: dict) -> dict:
    merged = dict(trip)
    for k, v in new.items():
        if v not in (None, "", []):   # 空值不覆盖已有值
            merged[k] = v
    return merged

REQUIRED = ("location", "date", "people", "budget")
def is_ready(trip: dict) -> bool:
    return all(trip.get(k) is not None for k in REQUIRED)