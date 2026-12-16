"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/16
@Desc    : 只重跑 A4：读取 main.py 保存的上一次运行快照（debug/last_state.json），
           不再运行 A1~A3，也默认不再请求高德路线接口（读 debug/route_raw.json 缓存，没有才请求并记录）。
           用法：
               python replay_a4.py          # 读缓存，没有再请求
               python replay_a4.py --live   # 不用缓存，路线接口全部实时请求
@Version : 1.0
"""

import asyncio
import sys

from debug_tools import load_snapshot, enable_route_cache, SNAPSHOT_PATH
from route_agent import route_planning_agent, router_planning_func


async def main(live: bool):
    enable_route_cache(not live)
    state = load_snapshot()
    print(f">>> 读取快照：{SNAPSHOT_PATH}")
    print(f">>> 用户需求：{state.get('query')}，意图：{state.get('intent')}，"
          f"候选景点 {len(state['candidates'])} 个，餐饮 {len(state['meals'])} 个，"
          f"路线接口：{'实时' if live else '优先读缓存'}")
    state["route_attempts"] = 0
    state.pop("conflicts", None)

    while True:   # 和主图里 route_planning -> router_planning_func -> route_planning 的回环一致
        update = await route_planning_agent(state)
        state.update(update)
        verdict = router_planning_func(state)
        print(f">>> 路由结果：{verdict}")
        if verdict != "reject":
            break
    print()
    print(state["reply"])


if __name__ == "__main__":
    asyncio.run(main(live="--live" in sys.argv))

