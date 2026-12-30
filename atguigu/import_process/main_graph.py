"""导入流程的主图：用 LangGraph 把 7 个节点串成一条流水线。

【整体流程】
    START
      |
    node_entry（判断上传的是 Markdown 还是 PDF）
      |-- 输入是 .md  -------------------------> node_md_img
      |-- 输入是 .pdf -> node_pdf_to_md ---------> node_md_img
                              |
                    node_document_split（文档切分）
                              |
                    node_item_name_recognition（识别主体名称）
                              |
                    node_bge_embedding（生成向量）
                              |
                    node_import_milvus（写入 Milvus）
                              |
                             END

【LangGraph 的三个核心概念】
1. StateGraph：图的构建器，state_schema 指定共享状态的数据类型。
2. Node（节点）：一个可调用对象。本项目里都是 NodeBase 的子类实例。
3. Edge（边）：决定节点之间的执行顺序。
       add_edge(A, B)                    A 执行完无条件去 B
       add_conditional_edges(A, fn, ...) A 执行完调用 fn，根据返回值决定下一跳

【两种写法】
本文件保留了两种等价写法，方便学习对照：
1. 上面被注释掉的“平铺写法”：所有 add_node / add_edge 直接写在模块里；
2. 下面的 MianGraphRunner 类写法：把构建和执行封装进类，是当前实际使用的版本。

注意：查询流程的图在 atguigu/query_process/mian_graph.py，不在本文件。
"""

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from atguigu.import_process.nodes.node_bge_embedding import NodeBGEEmbedding
from atguigu.import_process.nodes.node_document_split import NodeDocumentSplit
from atguigu.import_process.nodes.node_entry import NodeEntry
from atguigu.import_process.nodes.node_import_milvus import NodeImportMilvus
from atguigu.import_process.nodes.node_item_name_recognition import NodeItemNameRecognition
from atguigu.import_process.nodes.node_md_img import NodeMDImg
from atguigu.import_process.nodes.node_pdf_to_md import NodePDFToMD
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.logger import logger


# ============================================================================
# 写法一：平铺写法（全部注释掉，仅作学习对照，不参与运行）
#
# 特点：不用类封装，直接把建图语句按顺序写出来。
# 逻辑与下面的 MianGraphRunner 相同，只是组织方式不同。
# ============================================================================
# builder = StateGraph(state_schema=ImportGraphState)
#
# # add_node(节点名, 节点对象)
# # 节点名可以自己指定；后面 add_edge 和路由函数返回的也要是这个名称。
# builder.add_node(NodeEntry.name,NodeEntry())
# builder.add_node(NodePDFToMD.name,NodePDFToMD())
# builder.add_node(NodeMDImg.name,NodeMDImg())
# builder.add_node(NodeDocumentSplit.name,NodeDocumentSplit())
# builder.add_node(NodeItemNameRecognition.name,NodeItemNameRecognition())
# builder.add_node(NodeBGEEmbedding.name,NodeBGEEmbedding())
# builder.add_node(NodeImportMilvus.name,NodeImportMilvus())
#
# def after_entry_router(state):
#     """入口路由：读取 node_entry 写入的标记，决定下一跳。"""
#     is_md_read_enabled = state.get('is_md_read_enabled')
#     is_pdf_read_enabled = state.get('is_pdf_read_enabled')
#     if is_md_read_enabled:
#         return "NodeMDImg.name"  # 返回值是下文映射表的 key
#     elif is_pdf_read_enabled:
#         return NodePDFToMD.name  # NodePDFToMD.name 本身就是字符串 "node_pdf_to_md"
#     else:
#         return END
#
# builder.add_edge(START,NodeEntry.name)
# builder.set_entry_point(NodeEntry.name)
# # add_conditional_edges(起点, 路由函数, {路由返回值: 目标节点名})
# builder.add_conditional_edges(NodeEntry.name,after_entry_router,{
#     "NodeMDImg.name": NodeMDImg.name,   # 自定义别名用字符串表示
#     NodePDFToMD.name: NodePDFToMD.name, # 这里两边都是节点名字符串
#     END:END
# })
#
# builder.add_edge(NodePDFToMD.name,NodeMDImg.name)   # PDF 先转成 Markdown，再处理图片
# builder.add_edge(NodeMDImg.name,NodeDocumentSplit.name)
# builder.add_edge(NodeDocumentSplit.name,NodeItemNameRecognition.name)
# builder.add_edge(NodeItemNameRecognition.name,NodeBGEEmbedding.name)
# builder.add_edge(NodeBGEEmbedding.name,NodeImportMilvus.name)
# builder.add_edge(NodeImportMilvus.name,END)
#
#
# graph = builder.compile()
# init_state = {
#         "local_file_path" : r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用.pdf"
# }
#
# result = graph.invoke(init_state)
# logging.info(result)


# ============================================================================
# 写法二：类式写法（当前实际使用）
# ============================================================================
class MianGraphRunner:
    """导入图运行器。

    类名中的 Mian 是历史拼写（正确拼写应为 Main）。如果要改名，
    需要同时修改项目中所有引用它的地方。

    使用方式：
        result = MianGraphRunner.create_and_run(init_state)
    或：
        runner = MianGraphRunner()
        result = runner.run(init_state)
    """

    def __init__(self):
        # self 表示当前实例；self.builder 表示这个实例自己的属性。
        # 1. 创建图构建器，并指定 state 的类型。
        self.builder = StateGraph(state_schema=ImportGraphState)
        # 2. 注册所有节点。
        self.add_nodes()
        # 3. 连接节点之间的边和条件路由。
        self.add_edges()
        # 4. compile() 有构建开销，所以先设为 None，等第一次 run 时再编译（懒加载）。
        # self.graph = self.builder.compile()  # 立即编译的写法
        self.graph = None

    def add_nodes(self):
        """向图中注册所有导入节点。

        add_node(节点名, 节点对象)：
            - 第一个参数是节点名，后面 add_edge 和路由都用这个名字；
            - 第二个参数是节点实例，LangGraph 会调用它的 __call__()。
        """
        # 这里第一个参数使用每个节点类的 name 属性，第二个参数是节点实例。
        self.builder.add_node(NodeEntry.name, NodeEntry())
        self.builder.add_node(NodePDFToMD.name, NodePDFToMD())
        self.builder.add_node(NodeMDImg.name, NodeMDImg())
        self.builder.add_node(NodeDocumentSplit.name, NodeDocumentSplit())
        self.builder.add_node(NodeItemNameRecognition.name, NodeItemNameRecognition())
        self.builder.add_node(NodeBGEEmbedding.name, NodeBGEEmbedding())
        self.builder.add_node(NodeImportMilvus.name, NodeImportMilvus())

    def after_entry_router(self, state):
        """入口条件路由：根据 node_entry 的结果决定下一跳。

        返回值会作为“条件边”的结果，在映射表中查找真正的目标节点。
        三种情况：
            Markdown 输入：直接进入 node_md_img
            PDF 输入：先经过 node_pdf_to_md 转成 Markdown
            两者都不是：直接结束（实际在 node_entry 就已经会抛异常）
        """
        is_md_read_enabled = state.get('is_md_read_enabled')
        is_pdf_read_enabled = state.get('is_pdf_read_enabled')
        if is_md_read_enabled:
            return NodeMDImg.name
        elif is_pdf_read_enabled:
            return NodePDFToMD.name
        else:
            return END

    def add_edges(self):
        """连接固定流程和条件路由。

        - add_edge(A, B)：A 完成后一定去 B；
        - add_conditional_edges(A, fn, mapping)：A 完成后调用 fn，
          用 fn 的返回值去 mapping 中查目标节点。
        """
        # 图的起点：START 无条件进入 node_entry。
        self.builder.add_edge(START, NodeEntry.name)
        # set_entry_point 与上面这行作用重复，保留一个即可；
        # 两行同时存在不会报错。
        self.builder.set_entry_point(NodeEntry.name)

        # 条件边：node_entry 之后，根据 after_entry_router 的返回值分流。
        # 第三个参数是 {路由返回值: 目标节点名} 映射表。
        self.builder.add_conditional_edges(NodeEntry.name, self.after_entry_router, {
            NodeMDImg.name : NodeMDImg.name,
            NodePDFToMD.name : NodePDFToMD.name,
            END:END,
        })

        # 主干边：PDF 转换 -> 图片处理 -> 切分 -> 主体识别 -> 向量化 -> 入库 -> 结束
        self.builder.add_edge(NodePDFToMD.name, NodeMDImg.name)
        self.builder.add_edge(NodeMDImg.name, NodeDocumentSplit.name)
        self.builder.add_edge(NodeDocumentSplit.name, NodeItemNameRecognition.name)
        self.builder.add_edge(NodeItemNameRecognition.name, NodeBGEEmbedding.name)
        self.builder.add_edge(NodeBGEEmbedding.name, NodeImportMilvus.name)
        self.builder.add_edge(NodeImportMilvus.name, END)

    def run(self, state):
        """编译并执行导入图，返回最终 state。

        初始 state 至少需要 local_file_path（上传文件路径）；
        如果输入是 PDF，还需要 local_dir 指定输出目录。

        graph.invoke(state) 会按图定义的顺序执行节点，并返回最终状态。
        """
        # 第一次执行时才编译图；以后再次 run 会复用已编译的 graph。
        if self.graph is None:
            self.graph = self.builder.compile()
        return self.graph.invoke(state)

    @classmethod
    def create_and_run(cls, state):
        """创建运行器并立即执行导入图。

        @classmethod 表示类方法：第一个参数 cls 是类本身。
        调用 MianGraphRunner.create_and_run(state) 时，
        cls() 等价于 MianGraphRunner()。
        """
        return cls().run(state)


if __name__ == '__main__':
    # 直接运行本文件时，用示例 PDF 跑一遍完整导入流程。
    init_state = {
        "local_file_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用.pdf",
        "local_dir": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output"
    }

    # runner = MianGraphRunner()
    # result = runner.run(init_state)
    # logging.info(result)

    result = MianGraphRunner.create_and_run(init_state)
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 本文件只负责“把节点拼成图”，不包含具体业务逻辑。
# 2. 类式写法的三个方法各管一部分：
#       add_nodes() -> 图里有哪些节点
#       add_edges() -> 节点之间怎么走（包括条件路由）
#       run()       -> 编译图并执行
# 3. 条件路由的流程：node_entry 写入 is_*_read_enabled 标记，
#    after_entry_router 读取标记并返回节点名。
# 4. 懒加载：self.graph 初始为 None，第一次 run 时才 compile()，
#    之后复用编译结果，避免重复编译。
# 5. Web 层调用 create_and_run() 时会额外传入 task_id，
#    NodeBase 会据此记录进度和耗时；直接运行本文件调试时没有 task_id，
#    任务追踪相关数据会以 None 为键记录，但不影响主要流程。
# 6. 目前已知的小瑕疵（未改代码，仅供了解）：
#       - add_edge(START, ...) 和 set_entry_point(...) 重复；
#       - MianGraphRunner 的拼写应为 MainGraphRunner；
#       - 下面注释里用到了 logging.info，但文件没有 import logging；
#         如果取消注释，需要先导入 logging，或者改用 logger.info。
# ============================================================================
