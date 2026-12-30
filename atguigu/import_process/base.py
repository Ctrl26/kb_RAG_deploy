"""导入流程节点的抽象基类：NodeBase。

【为什么要有基类？】
导入流程里有 7 个节点。每个节点都需要做同样的“外围工作”：
    - 记录开始/结束日志
    - 标记节点正在运行、已完成
    - 记录节点耗时
    - 捕获异常并继续抛出

如果每个节点都复制一遍这些代码，既重复又容易遗漏。
所以这里把公共逻辑放到基类的 __call__ 中，子类只需要实现 process() 写业务逻辑。
这种设计叫做“模板方法模式”：父类规定流程骨架，子类填充具体步骤。

【写一个新节点的方式】
    class NodeXxx(NodeBase):
        name = "node_xxx"          # 必须设置，不能还是默认的 "node_base"

        def process(self, state):   # 必须实现，返回一个“部分 state”字典
            ...
            return {"某字段": 值}

【Python 小贴士】
- 继承：`class NodeXxx(NodeBase)` 表示 NodeXxx 继承了 NodeBase 的属性和方法。
- `__call__`：给类定义 __call__ 后，实例就可以像函数一样调用，即 `node(state)`。
- ABC + @abstractmethod：抽象基类机制，子类没有实现 process() 就不能创建实例。
- `self`：指向当前实例，`self.name` 就是当前节点的名字。
"""
import time
from abc import ABC, abstractmethod

from atguigu.tool.logger import logger
from atguigu.tool.task_utils import add_running_task, add_done_task, get_task_info, put_data, add_node_duration


class NodeBase(ABC):
    """所有导入节点的基类。

    name 有三个用途：
        1. 作为 LangGraph 中的节点名：add_node(NodeXxx.name, NodeXxx())
        2. 作为路由函数的返回值：router 返回节点名，决定下一步走哪个节点
        3. 作为日志和进度记录中的节点标识
    """

    name = "node_base"

    def __init__(self):
        # 子类忘记设置 name 时，在创建实例的阶段就直接报错，
        # 避免运行时出现含糊的 "node_base"。
        if self.name == "node_base":
            logger.error(f"{self.__class__.__name__}类没有配置名称，必须配置")
            raise Exception(f"{self.__class__.__name__}类没有配置名称，必须配置")

    def __call__(self, state):
        """LangGraph 执行节点时调用的入口，即 node(state)。

        这里统一完成四件事：
        1. 记录开始日志，并把节点标记为“运行中”；
        2. 调用子类的 process(state) 执行业务逻辑；
        3. 标记“已完成”，记录耗时和结束日志；
        4. 如果发生异常，记录日志后继续抛出，让上层知道任务失败。
        """
        task_id = state.get("task_id")
        try:
            # time.time() 返回当前时间戳（秒），两个时间相减就是耗时。
            start_time = time.time()
            logger.info(f"节点{self.name}开始执行")
            add_running_task(task_id, self.name)
            result = self.process(state)
            add_done_task(task_id, self.name)
            logger.info(f"节点{self.name}执行结束")
            end_time = time.time()
            add_node_duration(task_id, self.name, end_time - start_time)
            return result
        except Exception as e:
            logger.error(f"{self.name} 执行错误：{e}")
            # raise e 会把异常继续向上抛出，不在这里“吞掉”。
            # 这样调用方（例如后台任务）就能知道节点执行失败。
            raise e

    @abstractmethod
    def process(self, state):
        """子类必须实现的业务方法。

        参数 state 是当前的完整状态（但可能只包含上游已经写入的字段）。
        返回值是一个字典，只放本节点新增或修改的字段；
        LangGraph 会自动把它合并回总 state。
        """
        pass


# ============================================================================
# 【总结】
# 1. 模板方法模式：__call__ 是固定骨架（日志、状态、耗时、异常），
#    process 是子类自己实现的业务部分。
# 2. 两道检查：
#       - ABC + @abstractmethod：没有实现 process() 就不能创建实例；
#       - __init__ 检查 name：没有设置 name 也不能创建实例。
# 3. process() 返回的是“部分 state”，不是完整 state。
#    例如 NodeEntry.process 返回：
#       {"pdf_path": ..., "is_pdf_read_enabled": True, "file_title": ...}
# 4. 有了 __call__，每个节点文件末尾都可以这样单独调试：
#       node = NodeXxx()
#       result = node(init_state)
# 5. 任务进度由 task_utils 记录：add_running_task / add_done_task /
#    add_node_duration 都根据 task_id 写入进度，Web 接口可据此返回前端。
# ============================================================================
