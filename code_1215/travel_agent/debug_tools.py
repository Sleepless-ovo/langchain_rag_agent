"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/16
@Desc    : 调试辅助（借鉴 view.py 的思路）：
           1. 保存/读取一次运行的中间状态，之后可以只重跑 A4，不必再跑 A1~A3；
           2. 缓存高德路线接口的原始返回，重放时不再请求接口。
@Version : 1.0
"""

import json
import os

from pydantic import BaseModel

DEBUG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug")
SNAPSHOT_PATH = os.path.join(DEBUG_DIR, "last_state.json")
ROUTE_CACHE_PATH = os.path.join(DEBUG_DIR, "route_raw.json")

_route_cache_on = False


def enable_route_cache(on: bool = True):
    """开启后：路线接口先查缓存，没有再请求并记录。默认关闭，正常运行不受影响。"""
    global _route_cache_on
    _route_cache_on = on


def route_cache_enabled() -> bool:
    return _route_cache_on


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def route_cache_get(key: str):
    return _read_json(ROUTE_CACHE_PATH, {}).get(key)


def route_cache_put(key: str, text: str):
    os.makedirs(os.path.dirname(ROUTE_CACHE_PATH), exist_ok=True)
    cache = _read_json(ROUTE_CACHE_PATH, {})
    cache[key] = text
    with open(ROUTE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def _jsonable(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def save_snapshot(state: dict, path: str | None = None):
    path = path or SNAPSHOT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(state), f, ensure_ascii=False, indent=1)


def load_snapshot(path: str | None = None) -> dict:
    """读回快照，并把字典还原成 pydantic 对象"""
    from agent_state import WeatherResponse, ScenicSpotCandidate, MealCandidate, Preferences

    with open(path or SNAPSHOT_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("weather_info"):
        data["weather_info"] = WeatherResponse.model_validate(data["weather_info"])
    if data.get("prefs"):
        data["prefs"] = Preferences.model_validate(data["prefs"])
    data["candidates"] = [ScenicSpotCandidate.model_validate(c) for c in data.get("candidates") or []]
    data["meals"] = [MealCandidate.model_validate(m) for m in data.get("meals") or []]
    return data
