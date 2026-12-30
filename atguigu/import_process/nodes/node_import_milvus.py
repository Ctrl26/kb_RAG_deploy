"""把带向量的 chunk 持久化到 Milvus，是导入流程的最后一个数据库节点。

【这个节点在做什么】
前面的节点已经把文档切成了多个 chunk，并给每个 chunk 加上主体名、稠密向量和
稀疏向量。本节点负责把这些数据写进 Milvus 的 ``kb_chunks`` 集合。

“持久化”是指把程序内存里的临时数据保存到数据库。这样查询服务稍后启动时，
仍然可以从 Milvus 找到这些 chunk。

【完整处理流程】
1. 检查 ``chunks`` 和 ``file_title``，避免插入空数据；
2. 如果 ``kb_chunks`` 不存在，先创建字段结构 schema 和两个向量索引；
3. 把集合加载到内存；
4. 按 ``file_title`` 删除同一份文档的旧记录；
5. 批量插入当前的 chunks；
6. 把 Milvus 为每条记录生成的自增 id 写回 chunk，最后返回 chunks。

【为什么要先删除再插入】
重复导入同一份文档时，如果只执行 insert，数据库里会积累多份重复记录。
先按文件名删除旧数据，再插入本次结果，可以让导入操作具有幂等性：
无论执行多少次，同一文档最终只保留本次生成的一批记录。
需要注意，这里的“同一文档”是用 ``file_title`` 判断的；两个不同文件如果标题
完全相同，也会被当成同一份文档而互相覆盖。

【输入与输出】
输入：
    ``state["chunks"]``：每个字典至少应包含 schema 要求的字段；
    ``state["file_title"]``：文档标题，用作删除旧数据的条件。
输出：
    ``{"chunks": chunks}``。原字典会就地增加 Milvus 返回的 ``id``。

【Python 学习点】
- ``if not chunks``：空列表、None 等“空值”都会让条件成立，因此常用来校验输入。
- ``for idx, chunk in enumerate(chunks)``：同时获得下标和元素，用下标从 ids 取
  对应 id。
- ``data=chunks``：这里把整个字典列表作为一条批量插入请求传给 Milvus。
- ``filter = ...``：filter 与 Python 内置函数同名，但这里只是普通字符串变量；
  在当前函数作用域内，该名字会暂时指向这个字符串。
"""

import json

from pymilvus import DataType

from atguigu.config.config import MilvusConfig
from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger
from atguigu.tool.milvus_tool import get_milvus_client


class NodeImportMilvus(NodeBase):
    """把 chunk、元数据和两路向量写入 Milvus 的 ``kb_chunks`` 集合。"""

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        # 空数据写进数据库没有意义，还可能让后面的索引和设备产生歧义。
        chunks = state.get("chunks")
        file_title = state.get("file_title")

        if not chunks:
            logger.error("chunks不能为空")
            raise ValueError("chunks不能为空")

        if not file_title:
            logger.error("文件名不能为空")
            raise ValueError("文件名不能为空")

        milvus_client = get_milvus_client()
        collection_name = MilvusConfig.chunks_collection

        # has_collection 用来判断集合是否已经存在。集合存在时不会再次创建，
        # 因此后面如果给 schema 新增字段，旧集合不会自动更新。
        if not milvus_client.has_collection(collection_name=collection_name):
            # schema 描述集合中的字段、类型以及主键设置。
            # auto_id=True 表示 id 不由 Python 传入，而由 Milvus 自动生成。
            schema = milvus_client.create_schema(
                auto_id=True,
            )
            schema.add_field(
                field_name="id",
                datatype=DataType.INT64,
                is_primary=True,
            ).add_field(
                field_name="title",
                datatype=DataType.VARCHAR,
                max_length=500,
            ).add_field(
                field_name="file_title",
                datatype=DataType.VARCHAR,
                max_length=500,
            ).add_field(
                # 这里保存的是切分节点构造的正文文本，当前最大长度设为 5000。
                field_name="content",
                datatype=DataType.VARCHAR,
                max_length=5000,
            ).add_field(
                # part 记录片段序号；代码约定 0 表示没有再次切分。
                field_name="part",
                datatype=DataType.INT64,
            ).add_field(
                field_name="item_name",
                datatype=DataType.VARCHAR,
                max_length=500,
            ).add_field(
                # BGE-M3 的稠密向量是 1024 维浮点数组，维度必须与模型输出一致。
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=1024
            ).add_field(
                # 稀疏字段保存类似 {token_id: weight} 的稀疏向量。
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            # 向量字段需要建立索引，Milvus 才能高效地进行相似度检索。
            # IVF_FLAT 会先按聚类把向量分桶，查询时只检查部分候选桶。
            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                index_name="dense_vector_index",
                index_type="IVF_FLAT",
                field_name="dense_vector",
                # COSINE 衡量两个向量方向是否一致，常用于语义相似度。
                metric_type="COSINE",
                params={
                    # nlist    ：建索引时分成多少个簇（桶）。
                    # nprobe   ：查询时检查多少个簇；越多一般越准，但更慢。
                    "nlist": 128,
                    "nprobe": 10,
                }
            )

            # 稀疏向量使用倒排索引，只关注有值的词项，适合稀疏数据。
            index_params.add_index(
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX",
                field_name="sparse_vector",
                # IP 是 Inner Product（内积），这里用它比较稀疏向量。
                metric_type="IP",
            )

            # 传入 schema 和索引参数，一次完成集合与索引的创建。
            milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )

        # 搜索、查询或删除前，需要先把集合加载到内存。
        milvus_client.load_collection(collection_name=collection_name)

        # 构造过滤表达式前，先转义反斜杠、单引号和双引号，防止标题破坏表达式语法。
        # 注意：转义结果会重新赋给 file_title 这个局部变量；chunks 字典里原有的
        # file_title 没有同步变化。如果标题包含这类字符，两处保存的值可能不同。
        file_title = file_title.replace("\\","\\\\").replace("\'","\\'").replace('\"','\\"')
        # 过滤表达式的含义类似：只操作 file_title 等于当前文档标题的记录。
        filter = f"file_title == '{file_title}'"

        # 先删后插，使同一文件的重复导入不会堆积重复记录。
        milvus_client.delete(
            collection_name=collection_name,
            filter=filter,
        )

        # chunks 是字典列表。字典中的键需要对应 schema 中定义的字段名；
        # Milvus 会自动为每条记录生成 id，并在返回值里列出这些 id。
        result = milvus_client.insert(
            collection_name=collection_name,
            data=chunks,
        )

        # result.get("ids") 取出的通常是按插入顺序排列的 id 列表。
        # 用相同下标 idx 回填，数据库中的 id 和内存里的 chunk 就能对应起来。
        ids = result.get("ids")

        if ids:
            for idx, chunk in enumerate(chunks):
                # chunk["id"] = ids.pop(0)
                chunk["id"] = ids[idx]

        return {
            "chunks": chunks,
        }


if __name__ == '__main__':
    # 直接运行本文件时，会从固定绝对路径读取上一节点保存的调试数据。
    # 只有原开发目录下存在这个文件时，下面的代码才能直接运行。
    node = NodeImportMilvus()
    with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/embedding_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    init_state = {
        "chunks": chunks,
        "file_title":"万用表RS-12的使用"
    }

    result = node(init_state)
    logger.info(json_format(result))


# ============================================================================
# 【总结】
# 1. 导入流程会写入两个 Milvus 集合：kb_item_names 保存“文档主体名及向量”，由
#    node_item_name_recognition 写入；kb_chunks 保存“每个片段及向量”，由本节点写入。
# 2. 删除条件使用 file_title，而不是某个 chunk 的 id。因此同一个标题会被当作
#    同一份文档：重跑可以避免重复，两个文件同名时也会互相覆盖旧记录。
# 3. 插入成功后，Milvus 返回的一批 id 会被写回对应 chunk。回填使用下标对应，
#    依赖返回的 ids 顺序与传入 chunks 顺序一致。
# 4. 当前代码只会在集合不存在时创建 schema，不会修改已有集合。修改字段后若要
#    使用新结构，通常需要先处理旧集合或编写迁移逻辑。
# 5. 文件名会先转义再用于 filter；上方已说明，当文件名含特殊引号时，局部变量
#    和 chunk 内保存的原始 file_title 可能不一致。这是需要留意的实现细节。
# ============================================================================
