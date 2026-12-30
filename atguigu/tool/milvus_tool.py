"""Milvus 工具集：连接向量数据库，并执行“稠密 + 稀疏”混合检索。

【这个文件做什么】
导入阶段把文档切片和向量写进 Milvus；查询阶段再从 Milvus 里找相似内容。
本文件提供三个工具函数：
    get_milvus_client()  获取全局唯一的 MilvusClient（连接对象）
    get_reqs()           构造稠密、稀疏两路检索请求
    hybrid_search()      执行混合检索，并用 WeightedRanker 按权重融合两路结果

【RAG 概念小贴士】
- 集合（collection）：可以理解为 Milvus 里的“表”。
- 稠密向量检索：比较整体语义，适合“意思相近但用词不同”的搜索。
- 稀疏向量检索：比较关键词/token 的匹配程度，适合专有名词、型号等。
- 混合检索：两路一起查，再按权重合并，效果通常更稳。

【默认相似度算法（metric）】
    dense  -> COSINE（余弦相似度，越接近 1 越相似）
    sparse -> IP（内积，越大越相似）
这两个设置要与建集合、建索引时的 metric_type 保持一致。

【查询阶段的使用位置】
- node_item_name_confirm：在 item_name 集合中匹配商品名称，权重 (0.8, 0.2)
- node_search_embedding：在 chunks 集合中检索文档切片，权重 (0.7, 0.3)
- node_search_embedding_hyde：同样检索切片，但查询文本包含 HyDE 假设答案，权重 (0.6, 0.4)
"""

from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker

from atguigu.config.config import MilvusConfig

# 单例：整个进程复用一个 MilvusClient，避免反复创建连接。
milvus_client = None

def get_milvus_client():
    """获取全局唯一的 MilvusClient；连接地址来自 .env 的 MILVUS_URL。"""
    global milvus_client
    if milvus_client is None:
        milvus_client = MilvusClient(
            uri=MilvusConfig.milvus_url,
        )
    return milvus_client


def get_reqs(
        dense_data,  # 稠密查询向量
        sparse_data,  # 稀疏查询向量（{token_id: weight} 字典）
        dense_anns_field,  # 稠密向量字段名，例如 "dense_vector"
        sparse_anns_field,  # 稀疏向量字段名，例如 "sparse_vector"
        limit=10,  # 每一路各自先取多少条候选
        dense_params=None,  # 稠密检索参数，默认使用 COSINE
        sparse_params=None,  # 稀疏检索参数，默认使用 IP
        expr=None,  # 过滤条件（可选），类似 SQL 的 WHERE
):
    """构造稠密、稀疏两路检索请求，返回 [dense_req, sparse_req]。

    可以把 AnnSearchRequest 理解为“发给 Milvus 的一条检索指令”，
    hybrid_search 需要同时接收这两个子请求，才能做混合检索。
    """
    # 如果调用方没有传参数，就用默认的相似度算法。
    if dense_params is None:
        dense_params = {
            "metric_type": "COSINE",
        }
    if sparse_params is None:
        sparse_params = {
            "metric_type": "IP",
        }
    dense_req = AnnSearchRequest(
        data=dense_data,
        anns_field=dense_anns_field,
        limit=limit,
        param=dense_params,
        expr=expr,
    )
    sparse_req = AnnSearchRequest(
        data=sparse_data,
        anns_field=sparse_anns_field,
        limit=limit,
        param=sparse_params,
        expr=expr,
    )
    return [dense_req, sparse_req]

def hybrid_search(collection_name, reqs, limit=10, output_fields=None, ranker=(0.5, 0.5)):
    """在指定集合上执行混合检索，返回 Milvus 的原始结果。

    参数说明：
        collection_name：集合名，例如 MilvusConfig.chunks_collection
        reqs：get_reqs() 返回的两路检索请求
        limit：本意是最终返回条数，但现在函数内部写死了 10，形参暂时不生效
        output_fields：结果里要顺带返回的普通字段，如 ["file_title", "item_name"]
        ranker：(dense 权重, sparse 权重)，两数之和通常为 1

    返回值通常形如：[[{"id": ..., "distance": ..., "entity": {...}}, ...]]
    外层是列表，因为一次可能提交多个查询；这里每次只查一个查询。
    """
    # *ranker 是 Python 的“解包”写法：把元组 (0.7, 0.3) 展开成两个参数。
    # 等价于 WeightedRanker(0.7, 0.3)。
    weighted_ranker = WeightedRanker(*ranker)
    milvus_client = get_milvus_client()
    res = milvus_client.hybrid_search(
        collection_name=collection_name,
        reqs=reqs,
        # 注意：这里固定写成了 10，所以上面函数的 limit 形参目前不起作用。
        # 如果以后需要支持其他条数，可以改成 limit=limit。
        limit=10,
        output_fields=output_fields,
        ranker=weighted_ranker,
    )
    return res


# ============================================================================
# 【总结】
# 1. 三个工具函数分别负责：连接数据库、构造两路请求、执行混合检索。
# 2. 默认相似度算法：dense 用 COSINE，sparse 用 IP，必须与建索引时一致。
# 3. 各查询节点的权重：
#       node_item_name_confirm    -> (0.8, 0.2)，查 item_name 集合
#       node_search_embedding     -> (0.7, 0.3)，查 chunks 集合
#       node_search_embedding_hyde -> (0.6, 0.4)，查 chunks 集合
# 4. 目前已知的小问题（没有修改代码，仅作提示）：
#       - hybrid_search() 内部把 limit 写死了 10，外面传的 limit 不起作用；
#       - output_fields 如果不传 None，表现由 pymilvus 版本决定，建议显式传字段列表。
# 5. 导入时写入的 dense_vector / sparse_vector，正是这里 get_reqs() 要检索的字段。
# ============================================================================
