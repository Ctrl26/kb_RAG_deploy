"""任务进度追踪与 SSE 事件队列（保存在进程内存中）。

【这个文件解决什么问题？】
一次导入或问答可能要执行很多个节点（检查文件、切分、向量化、检索……）。
前端需要实时知道“现在做到哪一步了”，查询页还需要边生成边显示回答。
这个文件用一个 task_id 把“任务状态”和“消息队列”关联起来。

【两部分职责】
1. 任务进度追踪（导入页轮询 /status，查询页通过 SSE 接收 progress）
   以 task_id 为键，记录：
       - 正在运行的节点列表
       - 已完成的节点列表
       - 每个节点的耗时
       - 任务整体状态：processing / completed / failed
       - 节点英文名到中文展示名的映射（让前端显示中文）

2. SSE 事件队列（Server-Sent Events，服务器向浏览器持续推送消息）
   以 task_id 为键，为每个任务创建一个 Queue（先进先出队列）：
       - 图节点执行时调用 put_data()，把事件放进队列
       - query_service 从队列里取事件并发送给浏览器

【重要限制】
这些字典和队列都只保存在内存里：
    - 服务重启后状态会丢失；
    - 多个 worker 进程之间不能共享；
    - 队列目前没有清理机制，长期运行会占用内存。
"""

from queue import Queue
from collections import defaultdict
from typing import Dict, List

# -------------------- 任务进度追踪 --------------------

# defaultdict 是“带默认值的字典”：
#   defaultdict(list) 访问不存在的 key 时，会自动创建一个空列表 []；
#   defaultdict(dict) 访问不存在的 key 时，会自动创建一个空字典 {}。
# 类型提示 Dict[str, List[str]] 表示“键是字符串，值是字符串列表”。

# task_id -> 正在运行的节点名列表（保存英文节点名）
_tasks_running_list: Dict[str, List[str]] = defaultdict(list)
# task_id -> 已完成的节点名列表
_tasks_done_list: Dict[str, List[str]] = defaultdict(list)
# task_id -> {节点中文名: 耗时（秒）}
_tasks_duration: Dict[str, Dict[str, float]] = defaultdict(dict)

# task_id -> 任务整体状态
_tasks_status: Dict[str, str] = {}



TASK_STATUS_PROCESSING = "processing"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"

# 节点名 -> 中文展示名。
# 这里左边的英文就是 LangGraph 中注册节点时使用的 name，必须保持一致。
_NODE_NAME_TO_CN: Dict[str, str] = {
    "upload_file": "开始上传文件",  
    "node_entry": "检查文件",
    "node_pdf_to_md": "PDF转Markdown",
    "node_md_img": "Markdown图片处理",
    "node_item_name_recognition": "主体名称识别",
    "node_document_split": "文档切分",
    "node_bge_embedding": "向量生成",
    "node_import_milvus": "导入向量库",

    # --- 查询流程节点 ---
    "node_item_name_confirm": "确认问题产品",
    "node_answer_output": "生成答案",
    "node_rerank": "重排序",
    "node_rrf": "倒排融合",
    "node_web_search_mcp": "网络搜索",
    "node_search_embedding": "切片搜索",
    "node_search_embedding_hyde": "切片搜索(假设性文档)",
    "node_multi_search": "多路搜索",
    "node_join": "多路搜索合并",
}


def _to_cn(node_name: str) -> str:
    """将节点名转换为中文展示名；若无映射则返回原名。"""
    # dict.get(键, 默认值)：找到就返回对应中文名，找不到就返回原名。
    return _NODE_NAME_TO_CN.get(node_name, node_name)

def add_running_task(task_id: str, node_name: str) -> None:
    """把节点标记为“运行中”。

    返回类型 -> None 表示这个函数不返回有意义的值，只修改内存里的状态。
    """
    # defaultdict 的特性：如果 task_id 不存在，会自动创建空列表。
    running = _tasks_running_list[task_id]

    # 防止同一个节点被重复加入。
    if node_name not in running:
        running.append(node_name)

def add_done_task(task_id: str, node_name: str) -> None:
    """把节点标记为“已完成”，并从运行中列表中移除。"""
    # 如果节点还在运行列表中，先移除它。
    if node_name in _tasks_running_list[task_id]:
        _tasks_running_list[task_id].remove(node_name)

    # 再加入已完成列表（同样做去重）。
    done = _tasks_done_list[task_id]
    if node_name not in done:
        done.append(node_name)

def add_node_duration(task_id: str, node_name: str, duration: float) -> None:
    """记录某个节点的执行耗时，单位是秒，保留两位小数。"""
    cn_name = _to_cn(node_name)
    # round(x, 2) 把数字四舍五入到两位小数。
    _tasks_duration[task_id][cn_name] = round(duration, 2)

def update_task_status(task_id: str, status_name: str) -> None:
    """更新任务的整体状态，例如 processing、completed、failed。"""
    _tasks_status[task_id] = status_name

def get_running_task_list(task_id: str) -> List[str]:
    """返回正在运行的节点名称（已转换成中文）。"""
    # .get(键, 默认值) 在任务不存在时返回空列表，不会报错。
    running = _tasks_running_list.get(task_id, [])
    # 列表推导式：对每个节点名调用 _to_cn。
    return [_to_cn(n) for n in running]

def get_done_task_list(task_id: str) -> List[str]:
    """返回已完成的节点名称（已转换成中文）。"""
    done = _tasks_done_list.get(task_id, [])
    return [_to_cn(n) for n in done]

def get_node_durations(task_id: str) -> Dict[str, float]:
    """返回指定任务各节点的耗时；返回副本，避免外部直接改动内部字典。"""
    # dict(...) 创建一份浅拷贝。
    return dict(_tasks_duration.get(task_id, {}))

def get_task_status(task_id: str) -> str:
    """返回任务状态；如果还没有设置过，就返回空字符串。"""
    return _tasks_status.get(task_id, "")

def get_task_info(task_id: str) -> Dict[str, any]:
    """汇总任务状态、运行中节点、已完成节点和耗时。

    这个字典会直接返回给前端，或者作为 SSE 的 progress 事件发送。

    小提示：这里写的 any 其实是 Python 的内置函数 any()，
    不是标准的类型注解 Any。因为类型提示不会在运行时生效，所以目前不影响运行；
    更规范的写法是从 typing 导入 Any，然后写 Dict[str, Any]。
    """
    return {
        "status": get_task_status(task_id),
        "running_list": get_running_task_list(task_id),
        "done_list": get_done_task_list(task_id),
        "durations": get_node_durations(task_id)
    }


# -------------------- SSE 事件队列 --------------------

# task_id -> Queue（队列）。
# Queue 是先进先出（FIFO）的：先放进去的事件，会先被取出来。
q_dict = {}


def get_q(task_id):
    """获取指定任务的队列；如果还没有，就创建一个新的 Queue。"""
    if task_id not in q_dict:
        q_dict[task_id] = Queue()
    return q_dict.get(task_id)


def put_data(task_id, event, data):
    """往指定任务的队列里放一条事件。

    event：事件名，查询侧通常使用 progress、delta、final、error；
    data：事件附带的数据，后续会被 json.dumps 转成字符串，
          所以必须是字典、列表、字符串等可序列化的类型。
    """
    q = get_q(task_id)
    q.put({"event": event, "data": data})


def get_data(task_id):
    """取出队列中的下一条事件；队列为空时会阻塞等待。

    这里的“阻塞”是指函数停在这里等，直到有数据可拿。
    SSE 流之所以能持续推送消息，就是因为它在循环里等待队列的新数据。
    """
    q = get_q(task_id)
    return q.get()


# ============================================================================
# 【总结】
# 1. 本模块是 Web 层和节点层之间的“共享状态”：节点写，接口读，靠 task_id 关联。
# 2. 任务追踪函数的调用关系：
#       add_running_task / add_done_task / add_node_duration -> NodeBase.__call__ 自动调用
#       update_task_status / get_task_info -> Service 层维护任务整体状态
#       新增节点时，记得在 _NODE_NAME_TO_CN 中补上中文名映射。
# 3. SSE 队列：put_data() 入队，query_service.generate_data() 循环 get_data() 出队，
#    再包装成 `event: xxx\ndata: xxx\n\n` 发送给浏览器。
# 4. 需要留意：
#       - q_dict / _tasks_* 都在内存里，重启丢失，只能单进程使用；
#       - 队列只创建不清理，长期运行会占内存；
#       - put_data 的 data 最终要 json.dumps，不能直接放异常对象等不可序列化类型；
#       - get_data 会一直阻塞且没有超时，客户端断开后服务端线程可能还在等。
# ============================================================================
