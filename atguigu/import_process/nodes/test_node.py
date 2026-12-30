"""一个没有注册到主流程中的最小测试节点。

这个文件用来理解项目自定义的节点机制：

1. 具体节点继承 ``NodeBase``；
2. 子类实现 ``process``，把真正的业务写在里面；
3. 父类实现 ``__call__``，因此调用 ``node(state)`` 时，会先执行父类记录日志等
   公共逻辑，再调用子类的 ``process(state)``。

这里让 ``process`` 返回整数 100，是为了用最简单的返回值观察调用过程。
在真实 LangGraph 流程中，节点通常要返回字典形式的部分 state（例如
``{"chunks": chunks}``），LangGraph 才能把它合并进整体状态。这个测试节点没有
注册进图，所以目前不会影响正式流程，也不能直接当作真实节点使用。
"""

from atguigu.import_process.base import NodeBase
from atguigu.tool.logger import logger


class TestNode(NodeBase):
    """用于验证 NodeBase 调用规则的最小示例。"""

    name = "test_node"

    def process(self, state):
        # 这里的 state 暂时没有使用，只记录一条日志并返回一个整数。
        logger.info("测试节点业务执行")
        return 100


if __name__ == '__main__':
    # 调用实例时触发的是 NodeBase.__call__，不是直接调用 process。
    # 父类的公共逻辑完成后，再由父类调用 self.process(state)。
    node = TestNode()
    result = node({})
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 这个文件没有加入 main_graph，是单独观察 NodeBase 行为的示例。
# 2. 创建对象时，NodeBase.__init__ 会检查子类是否设置了 name。每个真实节点也
#    都需要这个名称，用来在 LangGraph 中标识节点。
# 3. __call__ 是 Python 的特殊方法：定义它以后，对象就可以像函数一样加括号调用。
# 4. 返回 100 只适合当前直接调用的小实验。真正交给 LangGraph 的节点应返回与
#    state 结构相容的字典，否则无法按预期合并状态。
# ============================================================================
