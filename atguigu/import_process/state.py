"""导入流程的共享状态定义：ImportGraphState。

可以把这个 state 理解为整条导入流水线的“共享内存 / 数据包裹”：
每个节点从里面读取自己需要的数据，再返回一个只包含“新增或修改字段”的小字典，
LangGraph 会自动把小字典合并回总 state，然后交给下一个节点。

【为什么需要状态？】
节点之间并不直接互相调用，而是通过 state 传数据。
例如：
    node_entry 写入 md_path
    -> node_md_img 读取 md_path，处理后更新 md_path 和 md_content
    -> node_document_split 读取 md_content，生成 chunks
    -> 后面的节点继续往 chunks 里补充向量、id 等

【Python 小贴士：TypedDict】
- TypedDict 用来描述“这个字典应该有哪些键、每个键是什么类型”。
- 它只是类型提示，运行时不会检查，也不会自动填默认值。
- 如果某个键还没有被写入，state.get("键名") 会返回 None，
  所以节点里通常要先判断再使用，避免抛异常。

【chunks 里有什么？】
chunks 是一个列表（list），列表中的每个元素是字典（dict），即 list[dict]。
每个 chunk 最初包含 title、content、file_title、part；
后续节点还会继续往里面添加：
    item_name（主体名称）
    dense_vector / sparse_vector（向量）
    id（写入 Milvus 后返回的主键）
这些动态添加的键不会出现在 TypedDict 的字段声明中。
"""

from typing import TypedDict


class ImportGraphState(TypedDict):
    """导入流程中所有节点共享的数据字段。"""

    # ---------- 任务标识 ----------
    task_id: str  # 任务 ID，用来记录节点进度、日志和耗时

    # ---------- 路由标记 ----------
    # 由 node_entry 写入，main_graph 的 after_entry_router 读取，用来决定走哪条分支。
    is_md_read_enabled: bool    # True 表示输入是 Markdown
    is_pdf_read_enabled: bool   # True 表示输入是 PDF

    # ---------- 文件路径 ----------
    local_dir: str          # 输出目录（PDF 转换的 zip、图片、Markdown 都放在这里）
    local_file_path: str    # 用户最初上传的原始文件路径
    file_title: str         # 文档标题，一般是没有扩展名的文件名
    pdf_path: str           # PDF 文件路径（输入是 PDF 时使用）
    md_path: str            # Markdown 文件路径（可能是直接上传的，也可能是 PDF 转换得到的；
                            # node_md_img 处理后可能指向 *_new.md）

    # ---------- 文档内容 ----------
    md_content: str         # Markdown 全文
    chunks: list            # 文档切片列表，元素是字典
    # 主体名称（例如“万用表”）。
    # 注意：当前实现把 item_name 写进了每个 chunk，并没有回填到 state 顶层的这个字段。
    item_name: str
    # 早期预留字段。现在向量直接保存在每个 chunk 的 dense_vector / sparse_vector 里，
    # 所以这个字段当前没有使用。
    embeddings_content: list

    # 说明：写入 Milvus 是 node_import_milvus 的最终动作，
    # 结果（主键 id）会回填到 chunks 里，不需要额外的 state 字段。


# ============================================================================
# 【总结】
# 1. state 是全流程唯一的数据载体。弄清每个字段由谁写入、由谁读取，就能看懂整张图：
#       node_entry                  写 is_*_read_enabled、pdf_path/md_path、file_title
#       node_pdf_to_md              写 md_path、md_content
#       node_md_img                 写 md_content、md_path（可能指向 _new.md）
#       node_document_split         写 chunks（每项含 title/content/file_title/part）
#       node_item_name_recognition  读 chunks/file_title，给每个 chunk 加 item_name，
#                                   同时把主体名称写入 Milvus 的 kb_item_names 集合
#       node_bge_embedding          给每个 chunk 加 dense_vector、sparse_vector
#       node_import_milvus          写入 Milvus 的 kb_chunks 集合，并回填 chunk["id"]
# 2. TypedDict 不做运行时校验，字段未写入时 state.get(...) 返回 None，
#    所以每个节点都要自己判断，不能想当然地认为某个字段一定存在。
# 3. 顶层 item_name 目前不会被赋值，实际使用的是每个 chunk 里的 item_name。
# 4. embeddings_content 是早期预留字段，当前没有使用。
# 5. 以后新增 state 字段时，必须在对应节点的返回值里写入，下游节点才能拿到。
# ============================================================================
