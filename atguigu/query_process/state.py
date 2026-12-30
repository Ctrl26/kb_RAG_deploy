"""查询流程在节点之间共享的数据结构。

LangGraph 执行查询时，会把一个字典依次传给各个节点。每个节点读取自己需要的
字段，并返回它产生的新字段。可以把这个字典理解为整条查询流程的“共享数据包”：

    用户输入
      → 主体确认与问题改写
      → 普通向量召回、HyDE 召回、Web 搜索并行执行
      → RRF 融合本地检索结果
      → Rerank 综合重排本地与网络结果
      → 组装提示词并生成最终答案

这个类继承自 ``TypedDict``。TypedDict 用字段名和类型描述一个字典应该长什么样，
主要是给编辑器、静态类型检查器和阅读代码的人看；它不会在运行时阻止代码写入
错误类型，也不保证每个字段一开始就存在。项目实际运行时经常传入不完整的字典，
节点普遍使用 ``state.get(...)`` 安全读取，所以阅读注释时要区分“类型声明上的
理想结构”和“某一时刻实际存在的字段”。

下面按用途给字段分组。并不是每次查询都会产生所有字段，例如直接回答用户时，
可能不会进入向量搜索，也就没有 ``embedding_chunks``。
"""

from typing import TypedDict, List


class QueryGraphState(TypedDict):
    """一次 RAG 查询在各节点之间传递的共享状态。"""

    # 会话与任务标识。task_id 用于把节点进度和流式输出对应到一次请求。
    session_id: str
    message_id: str
    task_id: str

    # 用户最初输入的问题。rewritten_query 是结合上下文改写后的版本。
    original_query: str

    # 三路召回分别写入自己的字段，因此并行执行时不会互相覆盖。
    embedding_chunks: list
    hyde_embedding_chunks: list
    web_search_docs: list

    # rrf_chunks 只融合两路本地向量召回的结果。
    # reranked_docs 会把本地结果和 web_search_docs 一起交给重排模型。
    rrf_chunks: list
    reranked_docs: list

    # prompt 是准备发送给回答模型的内容，answer 是输出给用户的答案。
    # answer 还兼作路由信号：主体确认节点若已经生成“需要提醒用户”的文字，
    # 就把它放入 answer，条件路由据此跳过检索，直接进入输出节点。
    prompt: str
    answer: str

    # 意图识别阶段的辅助信息。item_names 可能包含多个名称；rewritten_query
    # 会把“它怎么用”之类的指代补成能独立理解的问题，history 来自历史对话。
    item_names: List[str]
    rewritten_query: str
    history: list


# ============================================================================
# 【总结】
# 1. QueryGraphState 的作用是约定“字段叫什么、通常是什么类型”。它不会创建对象，
#    也不会替节点补齐缺失字段；真正传递的是普通字典。
# 2. 三个召回节点可以并行，是因为它们分别写 embedding_chunks、hyde_embedding_chunks、
#    web_search_docs，而不是共同修改同一个字段。
# 3. node_rrf 只接收两路本地向量结果；Web 搜索不参加 RRF，而是在 node_rerank 中
#    与 rrf_chunks 合并，再交给重排模型统一排序。
# 4. answer 在不同阶段含义不同：主体确认节点用它暂存“直接回复用户的内容”，
#    输出节点用最终生成的完整答案更新它。因此路由前看到非空 answer，并不代表
#    已经完成 RAG 回答。
# 5. task_id 让后台任务状态和 SSE 流式输出彼此关联：节点基类用它记录进度，
#    答案输出节点用它找到对应请求的队列，Web 层据此向前端持续发送事件。
# ============================================================================
