"""MongoDB 工具：保存和查询聊天历史。

MongoDB 是一种文档数据库，数据以类似 JSON 的“文档”形式存放在“集合（collection）”里。
本项目使用两个集合：
    chat_history：每一条记录是一条聊天消息
    （Milvus 负责向量检索，MongoDB 负责保存对话文本和历史）

【一条聊天记录包含哪些字段？】
    session_id      会话 ID，用来区分不同用户的对话
    role            说话的角色："user"（用户）或 "assistant"（助手）
    text            消息正文
    rewritten_query 经过大模型改写后的问题
    item_names      这一轮对话中确认/提取到的商品名称列表
    ts              时间戳，用来按时间排序
    _id             MongoDB 自动生成的唯一 ID（类型是 ObjectId）

【本文件提供哪些函数？】
    get_mongo_client()         获取全局唯一的数据库连接客户端
    get_mongo_tool()           获取 chat_history 集合（第一次调用时创建索引）
    clear_history()            删除某个会话的全部历史
    get_recent_message()       取某个会话最近的若干条消息（最新在前）
    save_chat_message()        新增一条消息，或按 _id 更新已有消息
    update_item_names()        按 _id 批量更新商品名和改写后的问题

【索引是什么？】
索引就像书本的目录，能让数据库更快地找到数据。
create_index([("session_id", 1), ("ts", -1)]) 表示创建复合索引：
先按 session_id 升序（1），同一个会话内再按 ts 降序（-1）。
这正好对应“按会话筛选，再按时间倒序取最近 N 条”的查询方式。
"""

import time

from bson import ObjectId
from pymongo import MongoClient, mongo_client

from atguigu.config.config import MongoConfig

# 单例：整个进程复用一个 MongoClient，减少重复建立连接的开销。
mongo_client = None

def get_mongo_client():
    """获取全局唯一的 MongoDB 客户端。"""
    global mongo_client
    if mongo_client is None:
        mongo_client = MongoClient(MongoConfig.mongo_url)
    return mongo_client

# 单例：chat_history 集合对象也只创建一次。
mongo_tool = None

def get_mongo_tool():
    """获取 chat_history 集合；第一次调用时创建复合索引。"""
    global mongo_tool
    if mongo_tool is None:
        # 这里的局部变量名和全局变量同名，会暂时覆盖全局变量；
        # 它只在函数内使用，用来拿到数据库对象。
        mongo_client = get_mongo_client()
        db = mongo_client[MongoConfig.mongo_db_name]  # 选择数据库
        mongo_tool = db["chat_history"]  # 选择集合（类似“表”）
        # 创建复合索引：(session_id 升序, ts 降序)。
        # 下面这些查询可以充分利用该索引：
        #   1. 按 session_id 查询
        #   2. 按 session_id 查询并按 ts 排序
        # 如果只按 ts 查询，就无法利用这个复合索引。
        mongo_tool.create_index([("session_id", 1), ("ts", -1)])
    return mongo_tool


# -------------------- 增删改查工具函数 --------------------

def clear_history(session_id):
    """删除指定会话的全部聊天记录。"""
    mongo_tool = get_mongo_tool()
    # delete_many 会删除所有满足条件的文档。
    mongo_tool.delete_many({"session_id": session_id})

def get_recent_message(session_id, limit=10):
    """获取指定会话最近 limit 条消息，按时间倒序（最新的在最前面）。"""
    mongo_tool = get_mongo_tool()
    # find() 返回一个“游标”（cursor），可以继续链式调用 sort()、limit()。
    # 游标是惰性的：真正遍历它时，才会向数据库取数据。
    result = (
        mongo_tool.find({"session_id": session_id})
        .sort("ts", -1)  # -1 表示降序，即最新的在前
        .limit(limit)
    )
    # 注意：下面是调试时留下的一句 print，打印出来的是游标对象，不是消息内容。
    # 它不影响功能，但会多一行输出。
    print(result)
    # list(result) 才会真正执行查询，并把所有结果读成列表。
    return list(result)

def save_chat_message(session_id, role, text, rewritten_query=None, item_names=None, ts=None, message_id=None):
    """保存聊天消息：传了 message_id 就更新，否则插入一条新记录。

    返回值：
        插入新记录时返回 MongoDB 生成的 _id；
        更新已有记录时没有写 return，所以返回 None。
    """
    mongo_tool = get_mongo_tool()
    if message_id:
        # 有 message_id：按 _id 找到已有文档并更新字段。
        result = mongo_tool.update_one(
            {"_id": message_id},
            {
                # $set 是 MongoDB 的更新操作符：只更新列出的字段，其他字段保持不变。
                "$set": {
                    "session_id": session_id,
                    "role": role,
                    "text": text,
                    "rewritten_query": rewritten_query,
                    "item_names": item_names,
                    # 如果调用方传了 ts 就用 ts，否则用当前时间。
                    # 这是 Python 常见的写法：A or B，A 为假值时取 B。
                    "ts": ts or time.time(),
                }
            }
        )
    else:
        # 没有 message_id：插入一条新的文档。
        result = mongo_tool.insert_one(
            {
                "session_id": session_id,
                "role": role,
                "text": text,
                "rewritten_query": rewritten_query,
                "item_names": item_names,
                "ts": ts or time.time(),
            }
        )
        # inserted_id 是数据库为新文档生成的 _id，类型为 ObjectId。
        return result.inserted_id

def update_item_names(ids, item_names, rewritten_query=None):
    """按 _id 列表批量更新 item_names 和 rewritten_query。"""
    mongo_tool = get_mongo_tool()
    mongo_tool.update_many(
        # $in 表示“_id 等于列表 ids 中的任意一个值”。
        {"_id": {"$in": ids}},
        {
            "$set": {
                "item_names": item_names,
                "rewritten_query": rewritten_query,
            }
        }
    )



if __name__ == '__main__':
    pass
    # 下面几行是本地调试时可以取消注释的示例：
    # 先插入一条 message_id 指定的消息，再读取最近记录，最后清空会话。
    # session_id = "test_001"
    # save_chat_message(session_id,"user","咨询下烫金机aaa",message_id= ObjectId('6b28c7ebaca09afc3fa1b613'))

    # result = get_recent_message(session_id)
    # print(result)

    # clear_history(session_id)


# ============================================================================
# 【总结】
# 1. 两个单例：MongoClient（连接）+ chat_history 集合（并顺带建索引）。
# 2. 复合索引 (session_id 升序, ts 降序) 正是为 get_recent_message 的查询服务。
# 3. 四个操作函数：clear_history / get_recent_message / save_chat_message / update_item_names。
# 4. 阅读时要注意的几个实现细节：
#       - get_recent_message 返回的列表是“最新在前”的倒序；
#         调用方拼历史对话时如果在意先后顺序，需要先 reverse 或排序。
#       - save_chat_message 只有插入分支会 return inserted_id，
#         更新分支返回 None，依赖返回值的代码要留意。
#       - update_item_names 传入空列表时，$in: [] 匹配不到文档，但不会报错。
#       - get_recent_message 里的 print(result) 是调试残留，打印的是游标对象。
# 5. 回写流程：node_item_name_confirm 识别并确认商品名后，会调用
#    update_item_names，把最近几条历史记录的 item_names 和 rewritten_query 补上。
# ============================================================================
