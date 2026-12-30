"""把查询流程的 7 个节点组装成一张 LangGraph 图。

整体流程如下：

                   ┌─(answer 非空)──────────────────────────────→ node_answer_output → END
node_item_name_confirm
                   └─(answer 为空)─→ 并行执行三路召回：
                                       ├─ node_search_embedding_hyde ─┐
                                       ├─ node_search_embedding       ├→ node_rrf → node_rerank → node_answer_output → END
                                       └─ node_web_search_mcp        ─┘

【条件路由】
``after_item_name_confirm_router`` 读取 ``state["answer"]``：

- answer 有内容：主体确认节点已经准备好一段需要直接回复用户的文字，下一步直接
  进入输出节点；
- answer 为空：说明还需要查找知识，返回三个节点名组成的列表。

【并行与汇合】
LangGraph 收到节点名列表时，会把它们安排在同一个超级步中并行执行。这种“一对多”
分发常称为 fan-out。三个召回节点通过 add_edge 都指向 ``node_rrf``，因此
``node_rrf`` 要等三条分支都完成后才执行；这种“多对一”汇合叫 fan-in。

不过 Web 结果不会由 RRF 融合：RRF 节点只读取两路本地向量结果，Web 文档会在
后面的 Rerank 节点才与本地结果合并。

【文件名说明】
本文件实际叫 ``mian_graph.py``，是当前项目中保留的拼写形式。导入或运行它时
必须使用这个文件名，不能按常见拼写改成 ``main_graph``。

【Python 学习点】
- ``StateGraph`` 是图的构建器；``add_node`` 注册节点，``add_edge`` 连接固定路线，
  ``add_conditional_edges`` 则根据函数返回值选择下一步。
- ``@classmethod`` 标记类方法：它的第一个参数是类 ``cls``，可以直接用
  ``QueryMainGraphRunner.create_and_run(state)`` 调用，不必先手动创建对象。
- ``if self.graph is None`` 实现懒加载：第一次执行时才编译图，之后复用结果。
"""

from langgraph.constants import END
from langgraph.graph import StateGraph

from atguigu.query_process.nodes.node_answer_output import NodeAnswerOutput
from atguigu.query_process.nodes.node_item_name_confirm import NodeItemNameConfirm
from atguigu.query_process.nodes.node_rerank import NodeRerank
from atguigu.query_process.nodes.node_rrf import NodeRrf
from atguigu.query_process.nodes.node_search_embedding import NodeSearchEmbedding
from atguigu.query_process.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from atguigu.query_process.nodes.node_web_search_mcp import NodeWebSearchMcp
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger


class QueryMainGraphRunner:
    """查询图的运行器：add_nodes 注册 → add_edges 连边 → run 懒加载编译并执行。"""

    def __init__(self):
        # StateGraph 接收状态类型，让图知道节点读写的是 QueryGraphState 这种结构。
        self.builder = StateGraph(state_schema=QueryGraphState)
        self.add_nodes()
        self.add_edges()
        # 创建对象时暂不编译。第一次 run 时才 compile，后续 run 复用 self.graph。
        self.graph = None

    def add_nodes(self):
        """创建 7 个节点实例，并用各自的 name 注册到图中。

        ``NodeItemNameConfirm.name`` 是类属性，``NodeItemNameConfirm()`` 是实例。
        注册名必须与连边、条件路由返回的名字一致，否则图找不到对应节点。
        """
        self.builder.add_node(NodeItemNameConfirm.name, NodeItemNameConfirm())
        self.builder.add_node(NodeSearchEmbedding.name, NodeSearchEmbedding())
        self.builder.add_node(NodeSearchEmbeddingHyde.name, NodeSearchEmbeddingHyde())
        self.builder.add_node(NodeWebSearchMcp.name, NodeWebSearchMcp())
        self.builder.add_node(NodeRrf.name, NodeRrf())
        self.builder.add_node(NodeRerank.name, NodeRerank())
        self.builder.add_node(NodeAnswerOutput.name, NodeAnswerOutput())

    def after_item_name_confirm_router(self, state: QueryGraphState):
        """
        根据主体确认节点是否已经写出临时回复，决定直接输出还是继续检索。

        返回字符串表示只走一个目标节点；返回列表表示同时走多个目标节点。
        这里不需要 path_map，是因为返回的字符串或列表元素本身就是已经注册的
        节点名，LangGraph 可以直接把它们当作下一批节点。
        """
        answer = state.get("answer", "")
        if answer:
            return NodeAnswerOutput.name
        else:
            # 列表中的三个节点会并行执行。顺序不表示先后依赖。
            return [NodeSearchEmbeddingHyde.name, NodeSearchEmbedding.name,NodeWebSearchMcp.name]

    def add_edges(self):
        """连接固定路线，组成“确认 → 并行召回 → 汇合 → 重排 → 输出”的图。"""
        # set_entry_point 指定每次运行最先进入的节点。
        self.builder.set_entry_point(NodeItemNameConfirm.name)
        # 条件边的实际目标由 after_item_name_confirm_router 的返回值决定。
        self.builder.add_conditional_edges(NodeItemNameConfirm.name, self.after_item_name_confirm_router)
        # 三个分支都指向 node_rrf，形成 fan-in，RRF 会等三路全部结束。
        self.builder.add_edge(NodeSearchEmbeddingHyde.name, NodeRrf.name)
        self.builder.add_edge(NodeSearchEmbedding.name, NodeRrf.name)
        self.builder.add_edge(NodeWebSearchMcp.name, NodeRrf.name)
        # 之后的路线是固定顺序，最后到达 END 表示本次图执行结束。
        self.builder.add_edge(NodeRrf.name,NodeRerank.name)
        self.builder.add_edge(NodeRerank.name,NodeAnswerOutput.name)
        self.builder.add_edge(NodeAnswerOutput.name,END)

    def run(self,state):
        """编译并运行图，返回 LangGraph 整合后的最终 state。

        编译会把注册好的节点和边转换成可执行结构。``compile`` 结果保存在
        ``self.graph``，所以同一 runner 的第二次 run 不需要重新编译。
        这里传进去的是初始 state；各节点返回的字段会逐步合并进图状态。
        """
        if self.graph is None:
            self.graph = self.builder.compile()
        result = self.graph.invoke(state)
        return result

    @classmethod
    def create_and_run(cls,state):
        """先通过 ``cls()`` 创建对象，再调用该对象的 run，做到一行完成。"""
        return cls().run(state)

if __name__ == '__main__':
    # 直接运行本文件时使用的本地入口。真正的查询至少应提供 session_id、
    # original_query 和 task_id；下面留空只是为了展示图的调用方式，运行前需补齐。
    runner = QueryMainGraphRunner()
    init_state = {
        # "answer": "haha",   # 取消注释可测试「answer 非空直接输出」分支
    }
    result = runner.run(init_state)
    logger.info(json_format(result))


# ============================================================================
# 【总结】
# 1. add_nodes 负责“有哪些步骤”，add_edges 和条件路由负责“步骤怎样连接”，
#    两者分开写，修改流程时比较容易看出结构变化。
# 2. 条件路由返回列表可以 fan-out 成并行分支；多个分支都连到同一个节点形成
#    fan-in。并行成立的前提是各节点写不同 state 字段，避免互相覆盖。
# 3. node_rrf 只融合 embedding_chunks 和 hyde_embedding_chunks；web_search_docs
#    会在 node_rerank 里与 rrf_chunks 一起参与重排。
# 4. 直接执行本文件时，空 init_state 无法完成正常查询。NodeItemNameConfirm 会检查
#    session_id、original_query 等必要字段，实际 Web 调用还会提供 task_id。
# 5. query_service 用 create_and_run 启动图；task_id 让基类上报节点进度，
#    NodeAnswerOutput 则把 delta 和 final 事件写入对应队列，供 SSE 接口推送。
# ============================================================================
