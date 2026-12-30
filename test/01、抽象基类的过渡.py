# # todo 1、之前是函数节点，现在是类节点
# from langgraph.graph import StateGraph
#
#
# def a(state):
#     pass
#
# def b(state):
#     pass
#
#
# builder = StateGraph(state_schema=xxx)
# builder.add_node("a",a)
# builder.add_node("b",b)
# builder.add_node("c",b)





from abc import ABC, abstractmethod
class Base(ABC):

    def __call__(self,state):
        self.process(state)

    @abstractmethod  # 抽象方法，装饰器，此方法必须由子类实现，否则子类也不能实例化
    def process(self,state):
        pass

class A(Base):
    def process(self,state):
        print("a节点的逻辑")

class B(Base):
    def process(self,state):
        print("b节点的逻辑")