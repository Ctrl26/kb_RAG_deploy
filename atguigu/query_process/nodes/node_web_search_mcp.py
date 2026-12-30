"""通过网络搜索补充本地知识库之外的资料。

这个节点是查询流程中的第三路召回。前面两路都查询 Milvus，本节点则连接远程
MCP 服务并调用 ``bailian_web_search`` 工具。MCP 可以理解为一种统一的工具调用
协议：客户端按照服务公布的接口名和参数调用外部能力，而不必自己实现搜索引擎。

【处理步骤】
1. 从 state 取出改写后的问题；
2. 调用异步方法 ``web_search_mcp``；
3. 在异步方法里通过 ``MCPServerStreamableHttp`` 连接服务，并调用搜索工具；
4. 把工具返回的 JSON 文本解析为字典，读取其中的 pages 列表；
5. 把每条网页结果整理成统一结构，写入 ``web_search_docs``。

【输入与输出】
输入：state 中的 ``rewritten_query``，由主体确认节点产生。
输出：``{"web_search_docs": docs}``。每条 doc 包含：

- title：网页标题；
- content：搜索工具返回的 snippet（摘要片段）；
- url：网页地址；
- source：固定为 ``"web"``，方便下游区分本地与网络内容。

【同步与异步】
LangGraph 当前调用的是普通同步函数 ``process``，而 MCP 客户端使用 async/await。
``asyncio.run(...)`` 会创建事件循环，运行传入的协程，并等待它完成再取得结果。
``async with`` 则保证连接在使用结束后被关闭，类似普通 ``with`` 的自动清理。

【Python 学习点】
- ``await`` 表示等待一个异步操作完成；它只能出现在 ``async def`` 函数中。
- ``json.loads(text)`` 把 JSON 字符串解析回 Python 字典或列表。
- ``result.content[0].text`` 按位置从工具结果中取文本，默认返回结构包含 content
  列表，且第一项有 text 属性。
- 列表推导式遍历 pages，把网页数据转换成项目统一使用的 chunk 字典。
"""
import asyncio
import json
import os

from agents import Agent, Runner
from agents.mcp import MCPServerStreamableHttp
from agents.model_settings import ModelSettings

from atguigu.config.config import MCPConfig
from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger

class NodeWebSearchMcp(NodeBase):
    """调用远程 MCP 搜索工具，把网页结果转换成 web_search_docs。"""

    # 覆盖父类默认 name，供 LangGraph 注册和连接节点。
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState):
        """
        读取改写后的问题，运行异步搜索，并返回整理后的网络文档。

        如果工具返回内容不符合示例结构，例如 content 为空或 text 不是 JSON，
        当前代码没有 try/except 兜底，异常会由基类记录后继续抛给上层。
        """
        rewritten_query = state.get("rewritten_query")

        # self.web_search_mcp(...) 返回一个协程对象；asyncio.run 负责真正执行它。
        result = asyncio.run(self.web_search_mcp(rewritten_query))

        # 工具结果先取第一个 content 项的 text，再解析 JSON，最后取 pages。
        mcp_data = json.loads(result.content[0].text).get("pages")

        # snippet 是搜索服务提供的正文摘要，这里统一改名为 content，
        # 使后续 Rerank 和回答节点能按相同字段名读取本地与网络文档。
        chunks = [
            {
                "title":item.get("title"),
                "content":item.get("snippet"),
                "url":item.get("url"),
                "source":"web"
            }
            for item in mcp_data
        ]
        return {
            "web_search_docs": chunks
        }




    async def web_search_mcp(self,query,limit=10) -> None:
        """连接 MCP 服务并调用网页搜索工具，返回工具调用对象。

        返回类型标注是 ``None``，但函数实际 ``return result``。类型标注不会在运行时
        强制转换返回值，所以程序仍能正常使用 result；这里应留意标注与实现不一致。
        """
        token = MCPConfig.mcp_api_key
        # params 中的 url 和 Authorization 告诉客户端连接哪里、如何认证。
        # timeout 的单位为秒；cache_tools_list 让客户端缓存工具清单。
        async with MCPServerStreamableHttp(
            name="网络搜索mcp工具",
            params={
                "url": MCPConfig.mcp_base_url,
                "headers": {"Authorization": f"Bearer {token}"},
                "timeout": 10,
            },
            cache_tools_list=True,
        ) as server:
            # call_tool 本身是异步操作，所以要 await。
            # arguments 中的 query 用于搜索，count 表示希望返回的条数。
            result = await server.call_tool(
                tool_name="bailian_web_search",
                arguments={
                    "query":query,
                    "count":limit,
                }
            )
            return result






if __name__ == "__main__":

    # 单节点调试时直接提供改写后的问题；它不会执行主体确认节点。
    init_state = {
        "rewritten_query": "关于RSPRORS-12数字万用表如何使用"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    logger.info(json_format(result))



# ============================================================================
# 【总结】
# 1. 本节点把远程 MCP 工具包装成与本地召回相似的输出，但它不参与 RRF。原因是
#    网络结果没有 Milvus 的 id，并且字段结构与本地 chunk 不同。
# 2. web_search_docs 会与 node_rrf 产出的 rrf_chunks 一起进入 node_rerank，
#    由重排模型把两类候选放到同一个排序中比较。
# 3. snippet 被放进 content 字段；网络文档保存的是搜索摘要，不是完整网页正文。
# 4. 当前函数签名把返回值标为 ``None``，但实际返回 call_tool 的结果。Python 不会
#    在运行时检查标注，因此不会在这里自动报错，只是类型信息不准确。
# 5. 顶部 Agent、Runner、ModelSettings、os 等名字当前未使用。调用结果的结构和
#    JSON 格式也没有防御性检查；任何一个环节失败，都可能让本节点抛出异常。
# ============================================================================
