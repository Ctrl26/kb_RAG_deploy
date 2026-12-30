"""使用 BGE-M3 为每个 chunk 生成稠密向量和稀疏向量。

【这个节点在做什么】
文档切分后，每个 chunk 还是普通文本；Milvus 要按语义和关键词做检索，就需要把
文本转换成数值向量。BGE-M3 一次编码可以同时得到两路结果：

- 稠密向量（dense vector）：一段固定长度的浮点数，表示整体语义。即使两句文字
  不完全一样，只要意思接近，向量通常也会比较接近。
- 稀疏向量（sparse vector）：只记录有值的词项及其权重，形式类似
  ``{token_id: weight}``。它更擅长保留关键词信息。

实际查询时可以把两路结果融合，从而同时利用“意思相近”和“关键词相同”两种线索。

【数据如何流动】
输入：state 中的 ``chunks``，每个元素是已经带有 ``item_name`` 和 ``content``
的字典。
处理：
1. 每次取出 3 个 chunk 组成一批；
2. 把 ``item_name`` 和 ``content`` 拼成待编码文本；
3. 调用 ``get_bgem3_embedding`` 得到两路向量；
4. 把向量按相同顺序写回每个 chunk。
输出：``{"chunks": chunks}``。这里修改的是原字典，所以列表对象被原样返回。

为什么要手写每批 3 条？一次编码太多文本可能占用更多内存或显存，分批可以让资源
消耗更平稳。这个“3”是当前代码选定的批量大小，并不是 BGE-M3 的固定要求。

【Python 学习点】
- ``range(0, len(chunks), 3)``：按步长 3 生成 0、3、6……，用来确定每批起点。
- ``chunks[i:i + 3]``：列表切片，取出当前批次；结果是一个新列表，但里面的字典
  仍是原字典的引用。
- 列表推导式：用一行代码对一整批元素做同样的字符串拼接。
- ``for ... enumerate(...)``：同时取得位置和元素，让向量与 chunk 一一对应。
- 嵌套双引号的 f-string：当前项目使用了 Python 3.12 才支持的写法；在老版本中
  可能需要改用单引号，或先把值存入变量。
"""

import json

from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger


class NodeBGEEmbedding(NodeBase):
    """把每个 chunk 编码成稠密、稀疏两路向量，并写回 chunk 字典。"""

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        # 没拿到有效片段时直接报错，避免后面传入空列表却没有处理任何数据。
        chunks = state.get("chunks")
        if not chunks:
            logger.error("chunks不能为空")
            raise Exception("chunks不能为空")

        # range 的第三个参数是步长，因此 i 依次为 0、3、6……
        for i in range(0, len(chunks), 3):
            # 切片终点可以超过列表长度，Python 会自动截到末尾，不会因此报错。
            chunk_k_list = chunks[i:i + 3]

            # 对当前批次的每个字典取出 item_name 和 content，用换行连接。
            # 加入主体名，是为了让向量同时包含正文内容和文档主题。
            # 下面 f-string 在双引号内部再次使用双引号，需要 Python 3.12 或更新版本。
            chunk_k_str_list = [f"{item.get("item_name")}\n{item.get("content")}" for item in chunk_k_list]

            # 返回结构与输入一一对应：
            # {"dense": [向量1, 向量2, ...], "sparse": [向量1, 向量2, ...]}
            embeddings = get_bgem3_embedding(chunk_k_str_list)

            # idx 表示当前批中的位置；根据同一位置取向量，才能保证不会错配。
            for idx, chunk in enumerate(chunk_k_list):
                chunk["dense_vector"] = embeddings.get("dense")[idx]
                chunk["sparse_vector"] = embeddings.get("sparse")[idx]

        # 以前为了单节点调试，会把结果保存到文件。现在这两行没有运行。
        # 路径是原开发机器上的绝对路径，换环境或换文档后很可能无法使用。
        # with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/embedding_chunks.json", "w", encoding="utf-8") as f:
        #     json.dump(chunks, f, ensure_ascii=False, indent=4)

        return {
            "chunks": chunks,
        }


if __name__ == '__main__':
    # 这是直接运行本文件时的调试入口。它假设前一个节点已经把结果保存到下面这个
    # 固定位置；如果文件不存在，单文件运行就会报错。
    node = NodeBGEEmbedding()

    with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/item_name_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    init_state = {
        "chunks": chunks,
    }
    result = node(init_state)
    logger.info(json_format(result))


# ============================================================================
# 【总结】
# 1. 向量化没有新建一份 chunk 列表，而是在原来的 chunk 字典里增加字段。理解
#    “列表保存引用、字典本身是可变对象”，有助于看懂数据的就地更新。
# 2. 每个 chunk 最终会多出 dense_vector 和 sparse_vector 两个字段。它们之后会被
#    node_import_milvus 读取，并写入 Milvus 中对应的向量字段。
# 3. 待编码文本由 item_name 和 content 两部分组成。因此本节点依赖主体识别节点
#    已经先执行；如果 item_name 不存在，.get() 会得到 None，拼出的文本会变成
#    "None\n正文"。
# 4. 代码里硬编码了调试文件和绝对路径，但正式导入时真正传递数据依靠 state，
#    并不需要读取 embedding_chunks.json。
# ============================================================================
