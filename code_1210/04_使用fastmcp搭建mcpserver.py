"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/10 14:13
@Desc    : 
@Version : 1.0
"""

from fastmcp import FastMCP

mcp=FastMCP()

@mcp.tool
async def test()->str:
    """
    这是一个测试工具
    :return: 测试结果
    """
    return "测试成功"

@mcp.tool
async def test002()->str:
    """
    这是一个测试工具
    :return: 测试结果
    """
    return "测试成功002"

if __name__ == '__main__':
    mcp.run(transport="http",port=8002,host="127.0.0.1")
