"""导入流程的第一个节点：判断上传的文件类型，并决定后续分支。

【在流程中的位置】
    START -> node_entry -> （根据文件类型分流）
                            ├─ Markdown -> node_md_img
                            └─ PDF -> node_pdf_to_md -> node_md_img

【输入】
    state 中的 local_file_path：用户上传文件的完整路径。

【输出（只返回本节点新增的字段）】
    如果输入是 .pdf：
        {"pdf_path": 路径, "is_pdf_read_enabled": True, "file_title": 文件名}
    如果输入是 .md：
        {"md_path": 路径, "is_md_read_enabled": True, "file_title": 文件名}

紧接着，main_graph 里的 after_entry_router 会读取 is_*_read_enabled 标记，
决定下一跳是 node_pdf_to_md 还是 node_md_img。

【为什么用两个布尔标记，而不直接返回下一个节点名？】
节点只负责“写入事实”，路由函数再根据事实决定路线。
这样节点之间互不依赖，后续想调整流程时，只需要改图，不必改节点本身。
"""

from pathlib import Path

from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.logger import logger


class NodeEntry(NodeBase):
    """判断文件类型，并写入入口路由需要的数据。"""

    name = "node_entry"

    def process(self, state: ImportGraphState):
        # state 是普通字典。用 .get() 取值，键不存在时返回 None，不会抛异常。
        local_file_path = state.get("local_file_path")

        # 空字符串和 None 都会被 if not 判为“假”，所以这里同时判断了“没传”或“传了空值”。
        if not local_file_path:
            logger.error("文件路径必须存在")
            raise ValueError("文件路径必须存在")

        # pathlib.Path 是 Python 处理文件路径的工具类。
        # 相比手写字符串拼接，它能自动处理不同系统的路径分隔符，还提供很多现成属性。
        local_file_path_obj = Path(local_file_path)
        # .exists() 检查这个文件/目录在磁盘上是否真的存在。
        if not local_file_path_obj.exists():
            logger.error("文件必须存在")
            raise ValueError("文件必须存在")

        # 例如路径是 "/data/万用表RS-12的使用.pdf"：
        #   .suffix -> ".pdf"                 （带点的后缀）
        #   .stem   -> "万用表RS-12的使用"     （去掉后缀的文件名）
        #   .name   -> "万用表RS-12的使用.pdf" （完整文件名）
        suffix = local_file_path_obj.suffix
        file_title = local_file_path_obj.stem

        # lower() 转成小写，这样 .PDF 和 .pdf 都能识别。
        if suffix.lower() == ".pdf":
            return {
                "pdf_path": local_file_path,
                "is_pdf_read_enabled": True,
                "file_title": file_title,
            }
        elif suffix.lower() == ".md":
            return {
                "md_path": local_file_path,
                "is_md_read_enabled": True,
                "file_title": file_title,
            }
        else:
            logger.error("文件类型不支持")
            raise ValueError("文件类型不支持")


# 直接运行本文件时，用一条示例路径测试节点。
# 此时不会启动 LangGraph，而是直接调用 NodeEntry 实例（触发 NodeBase.__call__）。
if __name__ == '__main__':
    node = NodeEntry()
    init_state = {
        "local_file_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用.pdf"
    }
    result = node(init_state)
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 本节点是理解“节点返回部分 state + 条件路由”的最好例子：
#       节点写入 3 个字段 -> LangGraph 合并到总 state -> 路由函数读取标记。
# 2. 记住 Path 的三个属性：
#       suffix：后缀（带点，如 ".pdf"）
#       stem：去掉后缀的文件名（这里用作 file_title）
#       name：完整文件名（带后缀）
# 3. 用 suffix 判断类型，比判断路径里是否包含 "pdf" 更准确；
#    lower() 可以兼容 ".PDF" 这种大写写法。
# 4. 目前只支持 .pdf 和 .md，其他类型会直接抛出 ValueError。
#    以后要支持 docx/txt，需要在这里增加分支，并在 state 中补上对应的路由标记。
# 5. 本节点不读取文件内容，只返回路径和标记；具体处理交给下游节点。
# ============================================================================
