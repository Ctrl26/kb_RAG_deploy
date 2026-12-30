"""JSON 格式化工具：让打印出来的数据更好读。

JSON 是一种常见的数据交换格式。Python 的字典、列表可以直接转成 JSON 字符串。
这个文件提供 `json_format()`，相比标准库 `json.dumps()` 多做三件事：

1. ensure_ascii=False：中文原样输出，而不是变成 \\u4e07 这样的转义字符；
2. indent=4：自动换行并缩进 4 个空格，方便人阅读；
3. 自定义编码器 MongoJSONEncoder：支持 MongoDB 的 ObjectId。

主要用途是调试时打印数据，例如：
    logger.info(json_format(state))

【Python 小贴士】
`json.dumps()` 只能直接处理 dict、list、str、int、float、bool、None。
如果遇到 ObjectId 这类自定义对象，它会通过参数 `default=` 或 `cls=` 指定的方式
来决定如何转换；本文件选择继承 `json.JSONEncoder`，重写 `default()` 方法。
"""

import json

from bson import ObjectId


class MongoJSONEncoder(json.JSONEncoder):
    """自定义 JSON 编码器：把 MongoDB 的 ObjectId 转成字符串。"""

    def default(self, obj):
        # default() 只在 json 不知道怎么序列化 obj 时被调用。
        # isinstance(obj, ObjectId) 判断 obj 是不是 ObjectId 类型。
        if isinstance(obj, ObjectId):
            return str(obj)
        # 其他类型交还给父类处理；父类不认识时会抛出 TypeError。
        return super().default(obj)

def json_format(data):
    """把 Python 数据转成带缩进、中文不转义的 JSON 字符串。

    参数 data 可以是 dict、list、str 等能被 JSON 表示的数据；
    返回值是格式化后的字符串（str）。
    """
    # 如果想偷懒，也可以写 default=str，把所有不认识的类型都强转成字符串；
    # 但那样会掩盖数据类型问题。这里专门处理 ObjectId，更清晰安全。
    # return json.dumps(data, ensure_ascii=False, indent=4, default=str)
    return json.dumps(data, ensure_ascii=False, indent=4, cls=MongoJSONEncoder)

# ============================================================================
# 【总结】
# 1. 用途：调试时打印 state、接口响应，使中文可读、层级清晰。
# 2. 三个关键参数：
#       ensure_ascii=False  -> 中文不转义
#       indent=4            -> 缩进美化
#       cls=MongoJSONEncoder -> 支持 ObjectId（MongoDB 的 _id）
# 3. MongoJSONEncoder 只处理了 ObjectId。如果数据里还有 set、datetime、Path
#    等类型，json.dumps 仍会抛出 TypeError；这能帮助我们及时发现数据格式问题。
# 4. 以后需要支持新的类型时，在 MongoJSONEncoder.default() 里增加 isinstance
#    判断分支即可。
# ============================================================================
