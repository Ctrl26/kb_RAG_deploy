"""普通向量召回节点：用改写后的问题在本地知识库中做混合检索。

“召回”是指先从大量内容中找出一小批可能相关的候选片段。本节点使用 Milvus
同时执行两路搜索：

1. 稠密向量搜索：比较问题与 chunk 的语义是否接近；
2. 稀疏向量搜索：比较关键词和词项权重；
3. Milvus 的 WeightedRanker 再按 0.7 和 0.3 的权重融合两路排名。

这里的 0.7 对应稠密向量，0.3 对应稀疏向量，因为 get_reqs 返回的请求顺序是
“稠密在前、稀疏在后”。这组权重表示普通召回更重视语义相似度。

【处理步骤】
1. 从 state 读取改写后的问题 ``rewritten_query`` 和已确认的主体名 ``item_names``；
2. 对问题生成稠密、稀疏两路向量；
3. 用 ``item_name in [...]`` 限制只搜索当前主体的 chunk；
4. 对 ``kb_chunks`` 集合执行混合检索；
5. 把每条结果整理成统一字典，写入 ``embedding_chunks``。

【输入与输出】
输入依赖主体确认节点产生 ``rewritten_query`` 和 ``item_names``。
输出 ``{"embedding_chunks": chunks}``。每个 chunk 包含 Milvus 返回的业务字段、
原始距离值 ``score``，以及来源标记 ``source="local"``。

【Python 学习点】
- ``json.dumps(item_names)`` 把 Python 列表转换成类似 ``["名称"]`` 的 JSON 文本，
  用来嵌入 Milvus 的过滤表达式。
- 字典 unpacking ``**item.get("entity")`` 会把实体字典里的键值对展开到新字典中。
- 列表推导式把 Milvus 返回的每条结果转换成项目统一使用的 chunk 结构。
- ``res[0]`` 表示取外层第一个结果；本项目每次只提交一个查询，所以只处理这一项。
"""
import json

from atguigu.config.config import MilvusConfig
from atguigu.query_process import state
from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger
from atguigu.tool.milvus_tool import get_reqs, hybrid_search


class NodeSearchEmbedding(NodeBase):
     """使用普通问题的两路向量，从 Milvus 中召回相关 chunk。"""

     # 覆盖父类的默认 name，LangGraph 会用这个字符串注册和连接节点。
     name: str = "node_search_embedding"

     def process(self, state: QueryGraphState):

        # 这两个字段由上一步的主体确认节点准备。当前代码没有对 None 或空列表做
        # 额外校验，因此阅读时应把它们看成对上游的约定。
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        # 向量工具接收列表；即使只有一个问题，也必须放进列表中。
        # 外层多出来的一对圆括号没有改变参数值，列表仍然是 [rewritten_query]。
        embeddings = get_bgem3_embedding(([rewritten_query]))
        # 一次只编码一个问题，所以下标 0 就是这个问题对应的两路向量。
        dense_data = embeddings.get("dense")[0]
        sparse_data = embeddings.get("sparse")[0]

        # JSON 列表会生成 ["主体A", "主体B"] 这样的文本，再拼进 Milvus 过滤表达式。
        # item_names 中放的是已确认的文档主体，避免搜到其他主体的内容。
        expr = f"item_name in {json.dumps(item_names)}"
        # get_reqs 返回两个 AnnSearchRequest：第一个查 dense，第二个查 sparse。
        # 两个请求使用同一过滤条件 expr，所以都会遵守主体范围限制。
        reqs = get_reqs(
            dense_data=[dense_data],
            sparse_data=[sparse_data],
            sparse_anns_field="sparse_vector",
            dense_anns_field="dense_vector",
            expr=expr
        )

        # hybrid_search 返回 Milvus 原始结构。这里的一次查询对应 res[0]，
        # 其中每个 item 形如 {"entity": {...}, "distance": ...}。
        res = hybrid_search(
            collection_name=MilvusConfig.chunks_collection,
            reqs=reqs,
            # 元组顺序与 reqs 一致：先 dense 后 sparse。
            ranker=(0.7,0.3),
            # entity 中只请求这些业务字段，不会把整份向量传回 Python。
            output_fields=["id","title","file_title","content","item_name"],
        )

        # 构造统一的 chunk 字典。**entity 把其中所有字段直接放入新字典；
        # score 保存 Milvus 返回的 distance 原值，source 说明它来自本地知识库。
        # 这里不对 distance 的方向或范围作额外转换。
        chunks = [
            {
                **item.get("entity"),
                "score": item.get("distance"),
                "source":"local"
            }
            for item in res[0]
        ]
        return {
            "embedding_chunks": chunks,
        }




if __name__ == "__main__":
    # 这个入口绕过了主体确认节点，直接提供进行本节点检索所需的字段。
    init_state = {
        "rewritten_query": "关于RSPRORS-12数字万用表如何使用",
        "item_names": ["RSPRORS-12数字万用表"]
    }
    node_search_embedding = NodeSearchEmbedding()
    result = node_search_embedding(init_state)
    logger.info(json_format(result))



# ============================================================================
# 【总结】
# 1. 普通召回直接把改写后的问题编码成两路向量。它与 HyDE 召回最大的区别是：
#    这里不先让 LLM 生成假设答案。
# 2. expr 用 item_name 过滤，确保只召回当前已确认主体的 chunk。如果上游给出的
#    item_names 是空列表，表达式就会变成空集合条件，可能检索不到结果；当前代码
#    没有在这里拦截。
# 3. ranker=(0.7, 0.3) 的含义是“稠密语义权重 0.7、稀疏词项权重 0.3”。
# 4. 读返回值时要理解层级：hybrid_search 返回外层列表，本项目只运行一个查询，
#    因此先用 res[0] 取得这一项，再遍历其中的候选结果。
# 5. 顶部 from atguigu.query_process import state 当前未使用；
#    get_bgem3_embedding(([rewritten_query])) 的多余括号也不影响运行。
# ============================================================================
