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
    diet: str = Field(description="用户饮食偏好")
    place: str = Field(description="用户景点偏好")
    max_walk_distance: int | None = Field(default=None, description="最大步行距离，单位：米；用户说公里需换算")
    budget: float | None = Field(default=None, description="人均预算（元），用户未提及则为空")

# A1 输出：本轮用户明确提到或修改的字段（固定字段，不再用自由字典）
class TripChanges(BaseModel):
    location: str | None = Field(default=None, description="游览城市，本轮未提及则为空")
    date: str | None = Field(default=None, description="游览日期或时段，如'明天下午'，本轮未提及则为空")
    people: int | None = Field(default=None, description="人数，本轮未提及则为空")
    budget: float | None = Field(default=None, description="人均预算（元），本轮未提及则为空")
    diet: str | None = Field(default=None, description="饮食偏好或忌口，本轮未提及则为空")
    place: str | None = Field(default=None, description="景点偏好，本轮未提及则为空")
    max_walk_distance: int | None = Field(default=None, description="最大步行距离，本轮未提及则为空")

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
    name: str = Field(description="景点名称")
    location: str = Field(description="经纬度，格式'经度,纬度'，必须取自工具返回，不得填文字地址")
    address: str = Field(description="景点地址")
    source: str = Field(description="景点来源")

# 美食与休息候选（A3 输出）
class MealCandidate(BaseModel):
    category: str = Field(description="类别：午饭 / 茶歇 / 休息")
    name: str = Field(description="店名或地点名")
    location: str = Field(description="经纬度，格式'经度,纬度'，必须取自工具返回，不得填文字地址")
    address: str = Field(description="地址")
    price_per_person: float | None = Field(default=None, description="人均参考价（元），缺失时为空，展示时标为未知")
    source: str = Field(description="数据来源")

class State(TypedDict):
    query: str                             # 本轮用户输入
    trip: dict                             # 跨轮保存的行程事实（由主循环保管，A1 负责更新）
    intent: str                            # 用户意图
    prefs: Preferences                     # 用户偏好（由 trip 生成）
    reply: str                             # 给用户的回复或追问
    weather_info: WeatherResponse          # 天气信息
    candidates: list[ScenicSpotCandidate]  # 景点候选（A2 输出）
    meals: list[MealCandidate]             # 美食与休息候选（A3 输出）
    route: dict
    conflicts: list[str]
    route_attempts: int
    redo: list[str]

def merge_trip(trip: dict, new: dict) -> dict:
    merged = dict(trip)
    for k, v in new.items():
        if v not in (None, "", []):   # 空值不覆盖已有值
            merged[k] = v
    return merged

REQUIRED = ("location", "date", "people", "budget")

def is_ready(trip: dict) -> bool:
    return all(trip.get(k) is not None for k in REQUIRED)

def trip_text(trip: dict) -> str:
    """把行程事实拼成一句话，供 A2 / A3 作为输入"""
    return f"城市：{trip.get('location')}，时间：{trip.get('date')}，人数：{trip.get('people')}人"