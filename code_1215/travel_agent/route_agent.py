"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/16
@Desc    : A4 路线规划。模型只负责选站点、排顺序、选交通方式；
           通行时间由程序调用高德路线接口查询，时间相加、花费汇总、冲突判断全部由程序完成。
           冲突分两类：硬冲突（步行超限、超时、超预算、缺数据）决定行程是否可行；
           软问题（单段太久、通行占比高、连续餐饮、跨午饭没安排午饭）只影响体验，最多修正一轮。
@Version : 1.2
"""

import asyncio
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from langchain.agents.structured_output import ToolStrategy
from deepagents import create_deep_agent
from langchain.mcp import MCPAdapter

from agent_state import State
from agents import config, backend
from debug_tools import route_cache_enabled, route_cache_get, route_cache_put
from llm import llm

MAX_ATTEMPTS = 3               # 有硬冲突：1 次初排 + 最多 2 轮修正
SOFT_MAX_ATTEMPTS = 2          # 只有软问题：最多再修正 1 轮，之后带着提示交付
DEFAULT_WALK_LIMIT_M = 3000    # 用户没说步行上限时的默认值（米）
MAX_LEG_MINUTES = 45           # 软规则：单段通行超过这个分钟数算偏久
MAX_TRAVEL_SHARE = 0.35        # 软规则：通行时间占整个行程的比例上限
LUNCH_WINDOW = (11 * 60 + 30, 13 * 60 + 30)   # 午饭时间窗口

ROUTE_TOOLS = {
    "walking": "maps_direction_walking",
    "driving": "maps_direction_driving",
    "transit": "maps_direction_transit_integrated",
}
MODE_LABEL = {"walking": "步行", "transit": "公交/地铁", "driving": "打车/驾车"}
SKILL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SKILLS", "route-repair")


# ============ 数据模型 ============
class PlannedStop(BaseModel):
    ref: str = Field(description="候选编号，如 S1、M2，必须取自候选列表")
    stay_minutes: int = Field(description="在此停留的分钟数")
    mode_from_prev: Literal["walking", "transit", "driving"] = Field(
        description="从上一站到本站的交通方式；第一站随便填"
    )


class RoutePlan(BaseModel):
    stops: list[PlannedStop] = Field(description="按游览顺序排列的站点")
    reason: str = Field(description="一句话说明排序和取舍的理由")


@dataclass
class Spot:
    ref: str
    kind: str          # 景点 / 午饭 / 茶歇 / 休息
    name: str
    location: str      # "经度,纬度"
    price: float | None


# ============ 工具函数 ============
def time_window(date_text: str | None) -> tuple[int, int]:
    """根据日期文字给出游览时间窗口（从 0 点起的分钟数）。第一版的固定假设，可按需调整。"""
    s = date_text or ""
    am, pm = "上午" in s, "下午" in s
    if (am and pm) or "全天" in s or "一天" in s:
        return 9 * 60, 20 * 60
    if pm:
        return 13 * 60, 21 * 60
    if am:
        return 9 * 60, 12 * 60
    if "晚" in s:
        return 18 * 60, 21 * 60 + 30
    return 9 * 60, 20 * 60


def fmt(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _to_text(raw) -> str:
    """把 MCP 工具的各种返回形式统一成字符串"""
    if isinstance(raw, tuple):
        raw = raw[0]
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for b in raw:
            if isinstance(b, dict):
                parts.append(b.get("text", ""))
            else:
                parts.append(getattr(b, "text", str(b)))
        return "".join(parts)
    return str(raw)


def _dig(obj, key):
    """在嵌套的 dict / list 里找第一个名为 key 的值，兼容不同的返回层级"""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _dig(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _dig(v, key)
            if r is not None:
                return r
    return None


def _parse_leg(mode: str, text: str, people: int) -> dict:
    """解析高德路线接口的返回；数据不对就抛异常，由上层重试或记为缺数据"""
    data = json.loads(text)
    if mode == "transit":
        item = _dig(data, "transits")[0]
        cost_pp = _num(item.get("cost")) or 0.0                  # 公交费用按人计
    else:
        item = _dig(data, "paths")[0]
        if mode == "driving":
            cost_pp = (_num(_dig(data, "taxi_cost")) or 0.0) / max(people, 1)   # 打车费用按车计，折算到人
        else:
            cost_pp = 0.0
    seconds = _num(item.get("duration"))
    meters = _num(item.get("distance"))
    if meters is None:
        meters = _num(_dig(data, "distance"))   # 公交方案里 distance 在整条路线层级，不在 transits[0] 里
    if seconds is None or meters is None:
        raise ValueError("返回里缺少 duration 或 distance")
    if mode == "walking":
        walk_m = int(meters)
    elif mode == "transit":
        walk_m = int(_num(item.get("walking_distance")) or 0)   # 公交途中需要走的路
    else:
        walk_m = 0
    return {
        "duration_min": math.ceil(seconds / 60),
        "distance_m": int(meters),
        "walk_m": walk_m,
        "cost_pp": cost_pp,
    }


async def query_leg(tool, mode: str, origin: str, dest: str, city: str, people: int, retries: int = 1):
    """查询相邻两站的通行时间。失败会重试，仍失败返回 None，并打印接口返回的内容方便排查。
    开启路线缓存（调试/重放用）时，先读缓存，没有再请求并记录原始返回。"""
    args = {"origin": origin, "destination": dest}
    if mode == "transit":
        args.update({"city": city, "cityd": city})
    key = f"{mode}|{origin}|{dest}|{city if mode == 'transit' else ''}"
    for attempt in range(retries + 1):
        text = None
        try:
            cached = route_cache_get(key) if route_cache_enabled() else None
            text = cached
            if text is None:
                if tool is None:
                    return None
                text = _to_text(await tool.ainvoke(args))
            leg = _parse_leg(mode, text, people)
            if cached is None and route_cache_enabled():
                route_cache_put(key, text)
            return leg
        except Exception as e:
            print(f">>> 路线查询失败（第{attempt + 1}次）{mode} {origin}->{dest}：{e!r} | 返回内容：{(text or '')[:200]!r}")
            if attempt < retries:
                await asyncio.sleep(0.6)
    return None


def humanize(text: str, pool: dict) -> str:
    """把模型说明里的编号（S1、M2）换成地点名称，避免用户看到内部编号"""
    for ref, spot in pool.items():
        text = re.sub(rf"(?<![A-Za-z0-9]){ref}(?![0-9])", spot.name, text)
    return text


def build_pool(candidates, meals) -> dict[str, Spot]:
    pool: dict[str, Spot] = {}
    for i, c in enumerate(candidates, 1):
        pool[f"S{i}"] = Spot(f"S{i}", "景点", c.name, c.location, None)
    for i, m in enumerate(meals, 1):
        pool[f"M{i}"] = Spot(f"M{i}", m.category, m.name, m.location, m.price_per_person)
    return pool


# ============ 确定性校验 ============
def soft_checks(route: dict, pool: dict[str, Spot], used_refs: list[str], start: int, end_t: int) -> list[str]:
    """软问题：不影响可行性，但体验不好。全部由程序判断，不经过模型。"""
    soft: list[str] = []
    for leg in route["legs"]:
        d = leg["duration_min"]
        if d is not None and d > MAX_LEG_MINUTES:
            soft.append(f"{leg['from']}→{leg['to']}（{MODE_LABEL[leg['mode']]}）单段约 {d} 分钟，"
                        f"超过 {MAX_LEG_MINUTES} 分钟")
    travel = sum(l["duration_min"] or 0 for l in route["legs"])
    total = end_t - start
    if total > 0 and travel / total > MAX_TRAVEL_SHARE:
        soft.append(f"通行时间合计约 {travel} 分钟，占整个行程的 {travel * 100 // total}%，偏高")
    stops = route["stops"]
    for a, b in zip(stops, stops[1:]):
        if a["kind"] != "景点" and b["kind"] != "景点":
            soft.append(f"连续安排了两个餐饮/休息站点：{a['name']}、{b['name']}")
    if stops and stops[0]["arrive_min"] < 13 * 60 and end_t > 12 * 60:
        has_lunch = any("午" in s["kind"] and LUNCH_WINDOW[0] <= s["arrive_min"] <= LUNCH_WINDOW[1] for s in stops)
        spare = [r for r, sp in pool.items() if "午" in sp.kind and r not in used_refs]
        if not has_lunch and spare:
            soft.append(f"行程跨过午饭时间（{fmt(LUNCH_WINDOW[0])}–{fmt(LUNCH_WINDOW[1])}）"
                        f"却没有安排午饭，候选里还有可用的午饭选择")
    return soft


async def evaluate(plan: RoutePlan, pool: dict[str, Spot], trip: dict, prefs, tools: dict):
    """查询通行时间，计算时间线与花费，返回 (route, 硬冲突, 软问题)。这里不经过模型。"""
    people = trip.get("people") or 1
    city = trip["location"]
    start, end = time_window(trip.get("date"))
    walk_limit = prefs.max_walk_distance or DEFAULT_WALK_LIMIT_M

    items, seen = [], set()
    for ps in plan.stops:
        spot = pool.get(ps.ref)
        if spot is None or ps.ref in seen:
            continue   # 忽略无效或重复的编号
        seen.add(ps.ref)
        items.append((spot, max(int(ps.stay_minutes), 10), ps.mode_from_prev, ps.ref))

    route = {
        "window": [fmt(start), fmt(end)],
        "stops": [], "legs": [],
        "plan": [{"ref": r, "stay": stay, "mode": mode} for _, stay, mode, r in items],
        "reason": humanize(plan.reason, pool),
        "missing": False, "cost_pp": 0.0, "unknown_price": 0, "end_time": None,
        "hard": [], "soft": [], "notes": [],
    }
    if not items:
        route["hard"] = ["方案中没有有效站点（编号必须取自候选列表）"]
        return route, route["hard"], []

    modes = [it[2] for it in items]
    notes: list[str] = []
    sem = asyncio.Semaphore(2)   # 限制并发，避免触发高德的请求频率限制

    async def fetch(i: int):
        async with sem:
            a, b = items[i - 1][0].location, items[i][0].location
            leg = await query_leg(tools.get(modes[i]), modes[i], a, b, city, people)
            if leg is None and modes[i] == "transit":   # 公交查询失败或没有方案：改按打车计算，并在回复里说明
                leg = await query_leg(tools.get("driving"), "driving", a, b, city, people)
                if leg is not None:
                    notes.append(f"{items[i - 1][0].name}→{items[i][0].name}：公交/地铁方案查询失败，已改按打车计算")
                    modes[i] = "driving"
            return leg

    legs = await asyncio.gather(*[fetch(i) for i in range(1, len(items))])

    hard: list[str] = []
    t, cost = start, 0.0
    for i, (spot, stay, _planned, _) in enumerate(items):
        mode = modes[i]
        if i > 0:
            prev = items[i - 1][0]
            leg = legs[i - 1]
            label = f"第{i}段 {prev.name}→{spot.name}（{MODE_LABEL[mode]}）"
            if leg is None:
                route["missing"] = True
                hard.append(f"{label}通行时间获取失败")
                route["legs"].append({"from": prev.name, "to": spot.name, "mode": mode,
                                      "duration_min": None, "distance_m": None})
            else:
                t += leg["duration_min"]
                cost += leg["cost_pp"]
                route["legs"].append({"from": prev.name, "to": spot.name, "mode": mode,
                                      "duration_min": leg["duration_min"], "distance_m": leg["distance_m"]})
                if leg["walk_m"] > walk_limit:
                    if mode == "walking":
                        hard.append(
                            f"{label}步行 {leg['walk_m']} 米（约 {leg['duration_min']} 分钟），超过上限 {walk_limit} 米")
                    else:
                        hard.append(f"{label}途中需步行约 {leg['walk_m']} 米，超过上限 {walk_limit} 米")
        arrive = t
        t += stay
        if spot.price is not None:
            cost += spot.price
        elif spot.kind != "景点":
            route["unknown_price"] += 1
        route["stops"].append({"ref": spot.ref, "kind": spot.kind, "name": spot.name,
                               "arrive": fmt(arrive), "depart": fmt(t),
                               "arrive_min": arrive, "depart_min": t, "price": spot.price})

    route["end_time"] = fmt(t)
    route["cost_pp"] = cost
    route["notes"] = notes
    for p, m in zip(route["plan"], modes):
        p["mode"] = m          # 以实际用于计算的交通方式为准
    if t > end:
        hard.append(f"预计 {fmt(t)} 结束，晚于时间窗口结束时间 {fmt(end)}，超出 {t - end} 分钟")
    if prefs.budget is not None and cost > prefs.budget:
        hard.append(f"人均花费约 {cost:.0f} 元（仅含餐饮，交通和门票未计入），超出预算 {prefs.budget:.0f} 元")
    soft = [] if route["missing"] else soft_checks(route, pool, [it[3] for it in items], start, t)
    route["hard"], route["soft"] = hard, soft
    return route, hard, soft


# ============ 提示词与回复 ============
A4_PROMPT = """
你是路线规划 agent，任务是从给定候选中选出站点并排好顺序，组合出一条可行路线。
交给主图的结果是：有序站点、每段交通方式和停留时间。
规则：
1. 只能使用候选列表里的编号（如 S1、M2），每个编号最多用一次，不得新增地点。
2. 按位置就近排序，减少绕行；餐饮点放在合适的时间段（午饭 11:30-13:30，茶歇 14:30-17:00）。
3. 站点之间的交通方式三选一：walking / transit / driving。距离近且天气好用步行，雨天或距离远优先 transit 或 driving。
   每段路程里需要步行的距离（包括乘公交途中的步行）不得超过用户给出的上限；距离较远时优先 driving，其次 transit。
4. 停留时间参考：景点 60-90 分钟，午饭 60 分钟，茶歇或休息 30-45 分钟。停留加通行的总时长必须落在时间窗口内。
5. 如果收到上一版方案和冲突，优先调整交通方式或停留顺序，其次删除优先级最低的站点，不要无视冲突原样返回。修正时不要新增上一版没有的站点。
6. reason 里用地点名称，不要出现 S1、M2 这样的编号，只描述你实际做出的安排和调整。
7. 尽量避免：单段通行超过 45 分钟；通行时间占整个行程超过三分之一；连续安排两个餐饮或休息站点；
   行程跨过午饭时间却不安排午饭（候选里有午饭时）。
8. 如果是对已有行程的局部修改，尽量保持其余站点和顺序不变，只做必要的调整。
注意：通行时间由系统另行查询，你不需要估算，也不要输出任何具体时间点。
"""


def build_prompt(pool, trip, prefs, weather, window, walk_limit, prev_route, prev_issues, modify_note="") -> str:
    spot_lines = []
    for s in pool.values():
        price = f"，人均{s.price:.0f}元" if s.price is not None else ""
        spot_lines.append(f"{s.ref} [{s.kind}] {s.name}，坐标 {s.location}{price}")
    text = (
        f"城市：{trip['location']}，时间：{trip.get('date')}（时间窗口 {fmt(window[0])}-{fmt(window[1])}），"
        f"人数：{trip.get('people')}人\n"
        f"人均预算：{prefs.budget if prefs.budget is not None else '未提供'}元，"
        f"每段路程需步行的距离上限（含公交途中的步行）：{walk_limit}米\n"
        f"天气：白天{weather.day}，晚上{weather.night}，{weather.low}~{weather.high}，{weather.wind}{weather.scale}\n"
        f"候选列表：\n" + "\n".join(spot_lines)
    )
    text += modify_note
    if prev_route and prev_issues:
        prev = " → ".join(
            f"{p['ref']}（{MODE_LABEL[p['mode']]}，停留{p['stay']}分钟）" for p in prev_route.get("plan", []))
        text += "\n\n上一版方案：" + prev + "\n存在的问题：\n" + "\n".join(f"- {c}" for c in prev_issues)
    return text


def describe_changes(prev: list[dict], cur: list[dict], pool: dict[str, Spot]) -> list[str]:
    """对比上一版和这一版方案，用程序描述改了什么（不经过模型）"""
    def name(ref):
        return pool[ref].name if ref in pool else ref

    pr, cr = [p["ref"] for p in prev], [p["ref"] for p in cur]
    out = []
    removed = [r for r in pr if r not in cr]
    added = [r for r in cr if r not in pr]
    if removed:
        out.append("删除站点：" + "、".join(name(r) for r in removed))
    if added:
        out.append("新增站点：" + "、".join(name(r) for r in added))
    if [r for r in pr if r in cr] != [r for r in cr if r in pr]:
        out.append("调整了游览顺序")
    prev_modes = {(pr[i - 1], pr[i]): prev[i]["mode"] for i in range(1, len(pr))}
    for i in range(1, len(cr)):
        old = prev_modes.get((cr[i - 1], cr[i]))
        if old and old != cur[i]["mode"]:
            out.append(f"{name(cr[i - 1])}→{name(cr[i])} 由{MODE_LABEL[old]}改为{MODE_LABEL[cur[i]['mode']]}")
    prev_stay = {p["ref"]: p["stay"] for p in prev}
    if any(p["ref"] in prev_stay and prev_stay[p["ref"]] != p["stay"] for p in cur):
        out.append("调整了部分站点的停留时间")
    return out


def render_history(route: dict, final: bool) -> list[str]:
    """把每一轮发现的问题和调整整理成记录，全部来自程序核对的结果"""
    hist = route.get("history") or []
    if len(hist) <= 1:
        if hist and not hist[0]["hard"] and not hist[0]["soft"]:
            return ["核对结果：步行距离、时间窗口、预算（仅含餐饮）、行程节奏均已由程序核对，无问题"]
        return []
    lines = ["调整记录："]
    for i, h in enumerate(hist):
        if h["attempt"] > 1:
            lines.append(f"- 第{h['attempt']}轮调整：" + ("；".join(h["changes"]) if h["changes"] else "行程结构没有实质变化"))
        issues = h["hard"] + [f"（建议）{s}" for s in h["soft"]]
        if issues and i == len(hist) - 1 and final:
            lines.append(f"- 第{h['attempt']}轮核对：仍有未解决项，见下方")
        elif issues:
            lines.append(f"- 第{h['attempt']}轮核对发现 {len(issues)} 处问题：")
            lines += [f"    · {c}" for c in issues]
        else:
            lines.append(f"- 第{h['attempt']}轮核对：无问题")
    return lines


def render(trip: dict, route: dict, final: bool) -> str:
    hard, soft = route.get("hard") or [], route.get("soft") or []
    if not route["stops"]:
        return "暂时没有排出可用的行程。\n" + "\n".join(f"- {c}" for c in hard + soft)
    lines = [
        f"{trip.get('location')} · {trip.get('date')} · {trip.get('people')}人 行程安排"
        f"（{route['window'][0]}–{route['end_time']}）",
        "",
    ]
    for i, s in enumerate(route["stops"]):
        if i > 0:
            leg = route["legs"][i - 1]
            if leg["duration_min"] is None:
                lines.append(f"   ↓ {MODE_LABEL[leg['mode']]}（通行时间未获取）")
            else:
                lines.append(f"   ↓ {MODE_LABEL[leg['mode']]} 约 {leg['duration_min']} 分钟 · "
                             f"{leg['distance_m'] / 1000:.1f} 公里")
        price = f" · 人均约 {s['price']:.0f} 元" if s["price"] is not None else ""
        lines.append(f"{i + 1}. {s['arrive']}–{s['depart']}  {s['name']}（{s['kind']}）{price}")
    note = "仅含餐饮；门票未计入，高德路线接口未返回交通费用，也未计入"
    if route["unknown_price"]:
        note += f"；{route['unknown_price']} 个站点价格未知，未计入"
    lines += ["", f"预计人均花费约 {route['cost_pp']:.0f} 元（{note}）",
              "开放时间：景点和餐厅的开放时间未核实，出行前请确认。"]
    lines += [f"路线说明：{n}" for n in route.get("notes") or []]
    hist_lines = render_history(route, final)
    if hist_lines:
        lines += [""] + hist_lines
    if hard:
        lines += ["", "未解决的问题，这份行程暂时不能确认可行：" if final else "待修正的冲突："]
        lines += [f"- {c}" for c in hard]
    if soft:
        lines += ["", ("另外还有以下可优化的地方：" if hard else "可优化的地方（不影响可行性）：")]
        lines += [f"- {c}" for c in soft]
    return "\n".join(lines)


# ============ A4 节点与路由 ============
async def route_planning_agent(state: State):
    trip, prefs, weather = state["trip"], state["prefs"], state["weather_info"]
    attempts = state.get("route_attempts", 0) + 1
    pool = build_pool(state.get("candidates") or [], state.get("meals") or [])
    if not pool:
        empty = {"window": ["", ""], "stops": [], "legs": [], "plan": [], "missing": True,
                 "hard": ["没有可用的景点和餐饮候选"], "soft": [], "history": []}
        return {"route": empty, "conflicts": empty["hard"],
                "route_attempts": attempts, "reply": "没有找到可用的候选地点，暂时无法规划路线。"}

    window = time_window(trip.get("date"))
    walk_limit = prefs.max_walk_distance or DEFAULT_WALK_LIMIT_M

    # 局部修改：把上一轮的行程交给模型作参照，要求尽量保持不变
    modify_note = ""
    if attempts == 1 and state.get("intent") == "modify":
        old_names = [s["name"] for s in (state.get("route") or {}).get("stops", [])]
        if old_names:
            name2ref = {s.name: r for r, s in pool.items()}
            old_txt = " → ".join(f"{name2ref[n]}（{n}）" if n in name2ref else f"{n}（已不在候选中）" for n in old_names)
            modify_note = (f"\n\n这是对已有行程的局部修改。用户的修改要求：{state['query']}\n"
                           f"原行程：{old_txt}")

    agent = create_deep_agent(
        model=llm,
        tools=[],
        system_prompt=A4_PROMPT,
        skills=["./SKILLS/route-repair"] if os.path.isdir(SKILL_DIR) else None,
        backend=backend,
        response_format=ToolStrategy(RoutePlan),
    )
    prev_route = state.get("route") if attempts > 1 else None
    prev_issues = state.get("conflicts") if attempts > 1 else None
    prompt = build_prompt(pool, trip, prefs, weather, window, walk_limit, prev_route, prev_issues, modify_note)
    result = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]})
    plan: RoutePlan = result["structured_response"]

    ignored: list[str] = []
    allowed = {p["ref"] for p in (prev_route or {}).get("plan", [])}
    if attempts > 1 and allowed:   # 修正阶段只允许调整交通方式、顺序或删减站点，不能新增站点
        ignored = [ps.ref for ps in plan.stops if ps.ref not in allowed]
        plan.stops = [ps for ps in plan.stops if ps.ref in allowed]

    async with MCPAdapter(config) as mcp_adapter:
        all_tools = {t.name: t for t in await mcp_adapter.list_tools()}
        tools = {mode: all_tools.get(name) for mode, name in ROUTE_TOOLS.items()}
        route, hard, soft = await evaluate(plan, pool, trip, prefs, tools)
    if ignored:
        route["notes"].append("修正阶段只允许调整交通方式、顺序或删减站点，已忽略模型新增的站点："
                              + "、".join(pool[r].name for r in ignored if r in pool))

    conflicts = hard + soft
    history = list((prev_route or {}).get("history") or [])   # 第一轮不继承上一个回合的记录
    changes = describe_changes((prev_route or {}).get("plan") or [], route["plan"], pool) if attempts > 1 else []
    history.append({"attempt": attempts, "hard": hard, "soft": soft, "changes": changes})
    route["history"] = history

    limit = MAX_ATTEMPTS if hard else SOFT_MAX_ATTEMPTS
    final = (not conflicts) or route["missing"] or attempts >= limit
    print(f">>> A4 第{attempts}轮：站点 {[p['ref'] for p in route['plan']]}，硬冲突 {hard}，软问题 {soft}")
    print(f">>> A4 模型说明（仅供调试，不展示给用户）：{route['reason']}")
    return {
        "route": route,
        "conflicts": conflicts,
        "route_attempts": attempts,
        "reply": render(trip, route, final),
    }


def router_planning_func(state: State):
    conflicts = state.get("conflicts") or []
    if not conflicts:
        return "pass"
    route = state.get("route") or {}
    limit = MAX_ATTEMPTS if route.get("hard") else SOFT_MAX_ATTEMPTS
    if route.get("missing") or state.get("route_attempts", 0) >= limit:
        return "max_retries"   # 缺关键数据或修正次数用完：保留已核实部分，说明缺口
    return "reject"            # 回到 A4，带着问题重排


# ============ 单独验证高德路线接口：python route_agent.py ============
if __name__ == "__main__":
    async def probe():
        async with MCPAdapter(config) as mcp_adapter:
            all_tools = {t.name: t for t in await mcp_adapter.list_tools()}
            o, d = "120.173273,30.238678", "120.164581,30.276814"   # 德寿宫 -> 自然博物院
            for mode, name in ROUTE_TOOLS.items():
                args = {"origin": o, "destination": d}
                if mode == "transit":
                    args.update({"city": "杭州", "cityd": "杭州"})
                raw = await all_tools[name].ainvoke(args)
                text = _to_text(raw)
                print(f"--- {mode} 原始返回（前 500 字）---")
                print(text[:500])
                print(f"--- {mode} 解析结果 ---")
                print(await query_leg(all_tools[name], mode, o, d, "杭州", 3))

    asyncio.run(probe())