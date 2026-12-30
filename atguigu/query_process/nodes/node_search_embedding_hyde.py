"""HyDE 召回节点：先生成假设答案，再用假设答案检索真实文档。

HyDE 是 Hypothetical Document Embedding 的缩写。用户的问题通常比较短，可能与
知识库里的原文措辞不同。这个节点先让 LLM 写出一段“看起来像答案的假设文本”，
再把原问题和假设文本放在一起做向量化。假设文本可能不完全正确，它的作用不是
直接回答用户，而是补充相关术语和语义，帮助向量检索找到真实文档。

【与普通召回的区别】
- 普通召回（node_search_embedding）：直接编码 ``rewritten_query``；
- HyDE 召回：编码 ``rewritten_query + 换行 + hyde_answer``；
- 普通召回的融合权重是 ``(0.7, 0.3)``，本节点使用 ``(0.6, 0.4)``，相对更重视
  稀疏向量的词项匹配；
- 两者都搜索本地 ``kb_chunks`` 集合，结果分别写入不同 state 字段。

【处理步骤】
1. 读取改写后的问题和已经确认的主体名；
2. 初始化聊天模型，用 HYDE_PROMPT 生成假设答案；
3. 对“原问题 + 假设答案”生成两路向量；
4. 用 ``item_name in [...]`` 限定主体范围，在 Milvus 中执行混合检索；
5. 把结果整理为统一 chunk 结构，返回 ``hyde_embedding_chunks``。

【Python 学习点】
- ``HYDE_PROMPT.format(rewritten_query=...)`` 把问题填进提示词模板；
- ``res.content`` 取出聊天模型响应中的文本内容；
- ``[f"{rewritten_query}\\n{hyde_answer}"]`` 是一个只含单个字符串的列表，
  换行符 ``\\n`` 把原问题和假设答案分隔开；
- 本节点与普通召回节点结构相似，可以对照阅读，观察哪些输入不同、哪些检索步骤
  保持不变。
"""
import json

from langchain.chat_models import init_chat_model

from atguigu.config.config import LLMConfig, MilvusConfig
from atguigu.config.prompt import HYDE_PROMPT
from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger
from atguigu.tool.milvus_tool import hybrid_search, get_reqs


class NodeSearchEmbeddingHyde(NodeBase):
    """通过 LLM 生成假设答案，再用“问题 + 假设答案”做混合向量召回。"""

    # 覆盖父类的默认 name，供 LangGraph 注册并连接节点。
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState):

        # 两个字段都由上游 node_item_name_confirm 提供。
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        # 这个 LLM 只负责写假设答案，不直接生成最终回答。
        llm = init_chat_model(
            model=LLMConfig.llm_default_model,
            model_provider="openai",
            base_url=LLMConfig.openai_api_base,
            api_key=LLMConfig.openai_api_key,
            temperature=LLMConfig.llm_default_temperature
        )

        # messages 是模型接口规定的消息列表。这里只传入 user 消息，
        # 因为 HYDE_PROMPT 本身就描述了“生成假设答案”的任务。
        message = [
            {"role":"user","content":HYDE_PROMPT.format(rewritten_query=rewritten_query)}
        ]

        # invoke 会同步调用模型，直到返回完整响应。
        res = llm.invoke(input=message)
        hyde_answer = res.content

        # 把原问题和假设答案拼成一段文本，再送给 BGE-M3。
        # 保留原问题可以避免假设答案偏离用户的原始意图。
        embeddings = get_bgem3_embedding([f"{rewritten_query}\n{hyde_answer}"])
        dense_data = embeddings.get("dense")[0]
        sparse_data = embeddings.get("sparse")[0]

        # json.dumps 把字符串列表转换成 Milvus 过滤表达式可识别的 JSON 数组文本。
        expr = f"item_name in {json.dumps(item_names)}"
        # get_reqs 依次创建稠密和稀疏两路搜索请求。
        reqs = get_reqs(
            dense_data=[dense_data],
            sparse_data=[sparse_data],
            sparse_anns_field="sparse_vector",
            dense_anns_field="dense_vector",
            expr=expr
        )

        # 用同样的问题向量语义，在本地 chunk 集合中找最相近的真实内容。
        res = hybrid_search(
            collection_name=MilvusConfig.chunks_collection,
            reqs=reqs,
            # 依次对应 dense、sparse。与 (0.7, 0.3) 相比，这一节点给 sparse
            # 更高权重，同时仍以 dense 为主。
            ranker=(0.6, 0.4),
            output_fields=["id", "title", "file_title", "content", "item_name"],
        )

        # 与普通召回一样，将 entity 展开，加上分数和来源。
        chunks = [
            {
                **item.get("entity"),
                "score": item.get("distance"),
                "source": "local"
            }
            for item in res[0]
        ]
        return {
            "hyde_embedding_chunks": chunks,
        }



if __name__ == "__main__":
    # 单文件调试时直接提供本节点需要的问题和主体名。
    init_state = {
        "rewritten_query": "关于RSPRORS-12数字万用表如何使用",
        "item_names": ["RSPRORS-12数字万用表"]
    }
    node_search_embedding_hyde = NodeSearchEmbeddingHyde()
    result = node_search_embedding_hyde(init_state)
    logger.info(json_format(result))

# ============================================================================
# 【总结】
# 1. HyDE 生成的文本不作为最终答案，只是检索时使用的“假设证据”。真实答案仍然
#    来自知识库中召回、重排后的内容。
# 2. 检索文本由原问题和假设答案拼接而成，所以本节点比普通召回多一次 LLM 调用。
# 3. 本节点的 ranker 是 (0.6, 0.4)，分别对应稠密和稀疏向量。对比普通召回的
#    (0.7, 0.3)，这里相对提高了词项匹配的权重。
# 4. 当前代码要求上游已经提供 rewritten_query 和 item_names，本节点自己不做
#    空值校验。普通召回节点与 HyDE 节点并行执行，但后者可以独立完成自己的搜索。
# ============================================================================
