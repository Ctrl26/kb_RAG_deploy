"""识别文档主体，并把主体信息保存到每个 chunk 和 Milvus。

【这个节点在做什么】
经过前面的切分后，一份文档会变成很多 chunk（文档片段）。本节点会根据前几个
片段的内容，让大语言模型判断这份文档主要讲的是谁或什么，例如某一种产品、
某个型号。这个结果保存在 ``item_name`` 中。

随后会做两件事：
1. 给每个 chunk 加上 ``item_name``，后面的向量化节点会把它和正文一起编码；
2. 把 ``item_name`` 单独做一次混合向量化，写入 Milvus 的 ``kb_item_names``
   集合。查询阶段可以在这个集合里查找名称相近的主体，帮助确认用户问的是
   哪一份文档。

【完整处理流程】
1. 从 state 读取 ``chunks`` 和 ``file_title``，并检查它们是否为空；
2. 取前 10 个 chunk，拼成一段最多 10000 字的文本作为识别上下文；
3. 调用 LLM，根据文件名和上下文提取 ``item_name``；
4. 确保 Milvus 中存在 ``kb_item_names`` 集合，没有就创建；
5. 对 ``item_name`` 生成稠密、稀疏两路向量，删除同一文档的旧记录，再插入新记录；
6. 把 ``item_name`` 写入每个 chunk，并返回更新后的 ``chunks``。

【输入与输出】
输入：
    state["chunks"]：上游 ``node_document_split`` 生成的片段列表，每个片段是字典；
    state["file_title"]：文档标题，也用于删除该文档以前写入的记录。
输出：
    ``{"chunks": chunks}``。这里的 chunk 是原字典对象，会就地增加 ``item_name``。
    注意，当前代码没有把 ``item_name`` 写到 state 的最外层。

【几个 RAG 概念】
- chunk：把长文档切开后得到的小片段。切分是为了让每段内容不超出模型的上下文
  限制，也让向量检索能够更精确地定位相关段落。
- 稠密向量（dense vector）：由模型生成的一串浮点数，用来表示语义；语义越接近，
  向量通常也越接近。
- 稀疏向量（sparse vector）：主要记录“哪些词或 token 出现了、权重是多少”，
  适合补充关键词匹配。BGE-M3 一次调用会同时生成这两种向量。
- 幂等：同一个操作执行多次，结果和执行一次相同。这里通过“先按文件名删除旧记录，
  再插入新记录”来避免重复导入产生多份相同数据。

【Python 学习点】
- ``state.get("chunks")``：从字典安全地取键，键不存在时返回 ``None``。
- ``chunks[:10]``：列表切片，得到前 10 个元素；原列表不会被修改。
- ``enumerate(..., start=1)``：遍历元素时同时取得序号，这里让输出从 1 开始。
- ``f"...{变量}..."``：f-string，把变量值直接嵌入字符串。
- ``self``：实例方法的第一个参数，代表当前对象，用它调用同一类里的其他方法。
- ``__call__``：本类继承的 ``NodeBase`` 定义了该方法，所以节点对象可以像函数一样
  通过 ``node(state)`` 调用。
"""

import json
from typing import Any

from langchain.chat_models import init_chat_model
from pymilvus import DataType, MilvusClient

from atguigu.config.config import LLMConfig, MilvusConfig
from atguigu.config.prompt import ITEM_NAME_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT_TEMPLATE
from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger
from atguigu.tool.milvus_tool import milvus_client, get_milvus_client


class NodeItemNameRecognition(NodeBase):
    """从文档片段中识别主体名称，并同步写入 chunk 和 Milvus。"""

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        # 先检查输入，避免后续拿着空列表或空标题调用模型和写数据库。
        chunks, file_title = self.get_chunks(state)

        # 只取前几个片段，既保留文档主题信息，也避免输入过长、消耗过多 token。
        chunk_k_str = self.get_chunk_k_str(chunks, file_title)

        # 让 LLM 从文件名和片段上下文中提取一个简短的主体名称。
        item_name = self.get_item_name(chunk_k_str, file_title)

        # 先确保集合已经存在，后面的删除、插入才有目标。
        collection_name, milvus_client = self.create_milvus_collection()

        # 保存主体向量，并把主体名称补进所有 chunk。
        self.embedding_and_insert(chunks, collection_name, file_title, item_name, milvus_client)

        # 下面两行是以前单文件调试时留下的代码，目前处于注释状态。
        # 路径是某台电脑上的绝对路径，换机器或换文档后不一定还能使用。
        # with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/item_name_chunks.json","w",encoding="utf-8") as f:
        #     json.dump(chunks,f,ensure_ascii=False,indent=4)

        return {
            "chunks": chunks,
        }

    def embedding_and_insert(self, chunks, collection_name, file_title, item_name,milvus_client):
        """
        对主体名做向量化，更新 Milvus 中的记录，并回填所有 chunk。

        参数说明：
        chunks：切分后的片段列表。函数会直接修改列表中的字典，给每个字典增加
            ``item_name``。
        collection_name：要写入的 Milvus 集合名，这里是 ``kb_item_names``。
        file_title：文档标题，用来找到并删除这份文档以前写入的主体记录。
        item_name：上一步从 LLM 得到的主体名称。
        milvus_client：已经初始化好的 Milvus 客户端。

        注意：函数参数本身没有写类型标注。后面会用转义后的 ``file_title``
        构造过滤条件，并把这个转义结果同时写入新记录；原 ``chunks`` 中的
        ``file_title`` 不会被修改。如果标题本身含引号等字符，这两种值可能
        并不相同。
        """
        # 工具函数接收“文本列表”，所以即使只有一条也要用 [item_name] 包起来。
        # 返回结构是 {"dense": [向量列表], "sparse": [稀疏向量列表]}，下面用下标 0
        # 取出这一条文本对应的向量。
        embeddings = get_bgem3_embedding([item_name])

        # Milvus 的搜索和查询通常要求集合已经加载到内存。
        milvus_client.load_collection(collection_name=collection_name)

        # Milvus 的过滤表达式要拼成一段字符串。如果标题含反斜杠或引号，直接拼接会
        # 破坏表达式语法，所以先逐个转义。
        file_title = file_title.replace("\\", "\\\\").replace("\'", "\\'").replace('\"','\\"')
        # 过滤表达式的作用类似 SQL 的 WHERE file_title = '某标题'。
        # 变量名 filter 正好和 Python 内置函数 filter 同名，会遮蔽内置名称；
        # 在本方法的局部范围内，它只是一个普通字符串变量。
        filter = f"file_title == '{file_title}'"

        # 先删除同一份文档以前生成的主体记录，再插入新记录。
        # 这样重复导入不会产生多份相同文档的数据。
        milvus_client.delete(
            collection_name=collection_name,
            filter=filter,
        )

        # Milvus 不要求每条数据都包含自增主键 id，但这里的业务字段名必须与
        # create_milvus_collection 中定义的 schema 完全一致。
        data = {
            "item_name": item_name,
            "file_title": file_title,
            "dense_vector": embeddings.get("dense")[0],
            "sparse_vector": embeddings.get("sparse")[0],
        }
        milvus_client.insert(
            collection_name=collection_name,
            data=data,
        )

        # 遍历列表时，chunk 是字典的引用；修改 chunk 就等于修改列表中的那个字典。
        # 后续 node_bge_embedding 会把 item_name 和 content 拼在一起再向量化。
        for chunk in chunks:
            chunk["item_name"] = item_name

    def create_milvus_collection(self):
        """
        获取 Milvus 客户端，并确保 ``kb_item_names`` 集合已经存在。

        如果集合不存在，就先定义 schema（字段、字段类型和长度），再分别给稠密向量
        和稀疏向量建立索引，最后调用 ``create_collection`` 一次性创建集合。
        如果集合已经存在，则跳过创建步骤。

        返回：``(collection_name, milvus_client)``，供后面的删除和插入操作使用。
        """
        milvus_client = get_milvus_client()
        collection_name = MilvusConfig.item_name_collection

        if not milvus_client.has_collection(collection_name=collection_name):
            # schema 可以理解为数据库表的结构说明：有哪些列、每列是什么类型。
            schema = milvus_client.create_schema(
                # 主键不手动传，由 Milvus 自动生成。
                auto_id=True,
            )
            schema.add_field(
                field_name="id",
                datatype=DataType.INT64,
                is_primary=True,
            ).add_field(
                field_name="item_name",
                datatype=DataType.VARCHAR,
                max_length=500
            ).add_field(
                field_name="file_title",
                datatype=DataType.VARCHAR,
                max_length=500
            ).add_field(
                field_name="dense_vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=1024
            ).add_field(
                field_name="sparse_vector",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )

            # 索引决定 Milvus 如何快速找到相近向量。
            # IVF_FLAT 会把向量分到多个桶里，查询时只检查其中一部分桶。
            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                index_name="dense_vector_index",
                index_type="IVF_FLAT",
                field_name="dense_vector",
                # COSINE 比较向量方向的接近程度，适合衡量文本语义相似度。
                metric_type="COSINE",
                params={
                    # nlist：建索引时把向量分成多少个簇（桶）。
                    "nlist": 128,
                    # nprobe：查询时检查多少个候选簇；越大通常越准确，但速度更慢。
                    "nprobe": 10,
                }
            )

            # 稀疏向量使用倒排索引，适合处理大量值为 0 的向量。
            index_params.add_index(
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX",
                field_name="sparse_vector",
                # IP（Inner Product，内积）是这里衡量稀疏向量相似度的方法。
                metric_type="IP",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE"
                }
            )

            # 把 schema 和两种索引交给 Milvus，一次完成集合创建。
            milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params
            )
        return collection_name, milvus_client

    def get_item_name(self, chunk_k_str: str, file_title: str):
        """
        根据文件名和片段上下文，调用大语言模型识别文档主体名。

        messages 是聊天模型常用的消息列表，每个字典包含 role 和 content：
        system 告诉模型要扮演什么角色，user 是本次任务的具体输入。
        prompt.py 中的用户模板用 ``.format(...)`` 填进文件名和上下文，然后发送给模型。

        模型输出可能带空格、换行或制表符。这里把它们统一删掉，得到较干净的名称。
        如果清理后为空字符串，就退回使用 ``file_title``，避免下游拿到空主体名。
        """
        llm = init_chat_model(
            model=LLMConfig.item_model,
            model_provider="openai",
            base_url=LLMConfig.openai_api_base,
            api_key=LLMConfig.openai_api_key,
            temperature=LLMConfig.llm_default_temperature
        )

        messages = [
            {"role": "system", "content": ITEM_NAME_SYSTEM_PROMPT},
            # format 会把模板中的占位符替换成变量内容，得到这次真正要发送的提示词。
            {"role": "user", "content": ITEM_NAME_USER_PROMPT_TEMPLATE.format(
                file_title=file_title,
                context=chunk_k_str
            )}
        ]

        # invoke 会同步等待模型返回，返回对象中的 content 才是文本答案。
        res = llm.invoke(input=messages)
        item_name = res.content.replace("\n", "").replace("\t", "").replace(" ", "")
        if not item_name:
            item_name = file_title
        return item_name

    def get_chunk_k_str(self, chunks, file_title: str) -> str:
        """
        取前 10 个 chunk 拼成一段上下文，并确保长度不超过 10000 字。

        每个片段按“序号、文件名、标题、内容”的格式拼接。重复出现文件名，是因为
        模型只看这一整段文本，需要从中知道内容属于哪份文档。

        每次拼接后检查总长度；一旦达到上限就截断并结束循环。这样做可以控制 token
        数量和请求长度，避免把整篇长文档都发给模型。
        """
        chunk_k_list = chunks[:10]
        # Python 不会自动给名字声明类型；这里按命名习惯用大写 MAX_LEN 表示常量。
        chunk_k_str = "\n"
        MAX_LEN = 10000

        for idx, chunk in enumerate(chunk_k_list, start=1):
            title = chunk.get("title")
            content = chunk.get("content")
            chunk_str = f"[切片{idx}]\n文件名:{file_title}\n标题:{title}\n内容:{content}\n"
            # += 会把新字符串接在旧字符串后面，并重新绑定到 chunk_k_str 这个名字。
            chunk_k_str += chunk_str
            if len(chunk_k_str) >= MAX_LEN:
                # 切片 [开始:结束] 不包含结束位置，所以 [:10000] 保留前 10000 个字符。
                chunk_k_str = chunk_k_str[:MAX_LEN]
                break
        return chunk_k_str

    def get_chunks(self, state: ImportGraphState) -> tuple[list, str]:
        """从 state 读取 chunks 和文件名，并检查二者都不能为空。

        返回值带有类型提示 ``tuple[list, str]``：调用方可以知道这里会返回
        “列表和字符串”组成的二元组。类型提示主要用于阅读和编辑器检查，
        Python 运行时不会据此自动验证。
        """
        chunks = state.get("chunks")
        file_title = state.get("file_title")

        if not file_title:
            logger.error("文件名不能为空")
            raise ValueError("文件名不能为空")

        if not chunks:
            logger.error("chunks不能为空")
            raise ValueError("chunks不能为空")
        return chunks, file_title

if __name__ == "__main__":
    # 直接运行本文件时，会从写死的绝对路径读取以前保存的切分结果。
    # 这是方便单节点调试的入口，路径和文档名都只适合原开发环境。
    node = NodeItemNameRecognition()
    with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/split_chunk_json","r",encoding="utf-8") as f:
        chunks = json.load(f)
    init_state = {
        "chunks": chunks,
        "file_title": "万用表RS-12的使用"
    }

    result = node(init_state)
    # NodeBase 定义了 __call__，所以 node(init_state) 等价于 node.process(init_state)。
    logger.info(json_format(result))


# ============================================================================
# 【总结】
# 1. 这个节点体现了调用 LLM 的常见步骤：准备上下文、套提示词模板、调用模型、
#    清理返回值，并在结果为空时提供兜底值。
# 2. item_name 会流向两个地方：写进每个 chunk，供后续正文向量化使用；单独向量化
#    后写入 Milvus 的 kb_item_names 集合，供查询阶段确认或查找文档主体。
# 3. 同一个文件名只保留最新的一条主体记录，是依靠“先删除再插入”实现的，
#    它并不依赖 Milvus 里的 id 是否相同。
# 4. 顶部导入的模块级 milvus_client 当前没有使用；真正写入数据使用的是
#    get_milvus_client() 返回的客户端。embedding_and_insert 的参数也没有写类型标注。
# 5. 当前 item_name 只写进 chunk 字典，没有写回 state 顶层；调试保存文件使用的是
#    固定绝对路径，换机器后通常不能直接使用。
# ============================================================================
