"""查询节点的公共基类：统一调用入口、日志、异常和进度上报。

每个查询节点都遵循同一套结构：

1. 继承 ``NodeBase``，并设置一个唯一的 ``name``；
2. 实现 ``process(state)``，在里面编写该节点的业务；
3. LangGraph 运行时调用节点对象，实际进入的是基类的 ``__call__``。

``__call__`` 像一层固定外壳：开始前记录任务状态并推送进度，中间调用子类实现的
``process``，结束后再把状态更新为完成。这样每个子节点不必重复写日志和进度逻辑，
只需要关心自己的业务。这个设计常称为“模板方法模式”：父类安排流程骨架，子类
填写可变的具体步骤。

“推送到 SSE 队列”是为了让网页实时看到处理进度。查询服务把任务 ID 放进 state，
节点通过 task_id 找到对应任务；前端连接流式接口后，就能收到 progress 等事件。

【Python 学习点】
- ``ABC``：Abstract Base Class，抽象基类，用来规定子类必须实现哪些方法。
- ``@abstractmethod``：标记抽象方法。若子类没有实现它，就不能实例化该子类。
- ``__call__``：把对象变成“可调用对象”，所以可以写 ``node(state)``。
- ``try/except``：捕获执行期间发生的异常；这里记录日志后再次 ``raise``，不吞掉错误。
- ``self.__class__.__name__``：取得当前实例所属类的名字，用于生成清楚的报错信息。
"""
from abc import abstractmethod, ABC

from atguigu.query_process.state import QueryGraphState
from atguigu.tool.logger import logger
from atguigu.tool.task_utils import add_running_task, put_data, get_task_info, add_done_task


class NodeBase(ABC):
    """规定查询节点的最小接口，并在每次调用时统一记录执行进度。"""

    name: str = "node_base"

    def __init__(self):
        """检查子类是否设置了节点名，防止误用默认名称注册到图中。"""
        if self.name == "node_base":
            raise ValueError(f"{self.__class__.__name__} 必须设置 name 属性")

    def __call__(self, state: QueryGraphState):
        """
        执行节点，并在业务前后统一完成日志与进度上报。

        执行顺序是：
        记录开始日志 → 把节点标记为运行中 → 推送进度 → 调用 self.process
        → 把节点标记为完成 → 再次推送进度 → 记录结束日志。

        如果 process 抛出异常，``except`` 会记录是哪个节点失败，然后继续 ``raise``。
        重新抛出是为了让上层知道自己没有成功，而不是返回一个看似正常的结果。
        """
        task_id = state.get("task_id")
        try:
            logger.info(f"{self.name} 开始执行...")
            add_running_task(task_id,self.name)
            put_data(task_id, "progress", get_task_info(task_id))
            result = self.process(state)
            add_done_task(task_id,self.name)
            put_data(task_id, "progress", get_task_info(task_id))
            logger.info(f"{self.name} 结束执行...")
            return result
        except Exception as e:
            logger.error(f"{self.name} 执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: QueryGraphState):
        """子类必须实现的核心业务，通常返回一个“部分 state”字典。"""
        pass


# ============================================================================
# 【总结】
# 1. 子类只写 process，日志、任务状态和异常记录由基类统一处理，减少重复代码。
# 2. 继承 ABC 并给 process 加 @abstractmethod 后，只继承而不实现 process 的类
#    无法创建实例。name 的检查则发生在 __init__ 中，默认名未修改也会报错。
# 3. process 返回的是部分字段，例如 {"embedding_chunks": chunks}；LangGraph 会把
#    这些字段合并到总 state，未返回的字段继续保留。
# 4. task_id 可能不存在，所以代码使用 state.get("task_id")。若它为空，进度工具
#    会按自身实现处理；节点基类不会在这里额外校验或中断。
# 5. 导入流程和查询流程各有一个 NodeBase，它们名字相同但位于不同模块，是相互
#    独立的类；分别继承时使用的是各自流程的基类。
# ============================================================================
