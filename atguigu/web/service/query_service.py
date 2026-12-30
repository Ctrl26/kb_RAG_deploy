"""聊天查询服务的 FastAPI 入口，默认端口为 8001。

本服务为 ``web/page/chat.html`` 提供以下接口：

- ``GET /health``：返回服务在线状态；
- ``GET /history/{session_id}``：读取最近会话历史；
- ``DELETE /history/{session_id}``：清空某个会话；
- ``POST /query``：接收问题并立即返回 task_id，后台执行查询图；
- ``GET /stream/{task_id}``：通过 SSE 推送节点进度、流式回答和结束事件。

【一次问答的完整流程】
1. 前端 POST /query，提交问题与 session_id；
2. 服务生成 task_id，并预先创建该任务对应的内存队列；
3. BackgroundTasks 在响应发出后运行查询图；
4. 各节点把 progress 写入队列；
5. 最终回答节点把 delta、final 写入同一队列；
6. 前端用 EventSource 连接 /stream/{task_id}；
7. 生成器不断从队列取事件，包装成 SSE 文本返回给浏览器。

【SSE 是什么】
SSE 是 Server-Sent Events（服务器发送事件）。它使用一条持续打开的 HTTP 响应，
让服务器不断向浏览器推送文本事件。每个事件通常包含 ``event:`` 事件名和
``data:`` 数据，最后用空行分隔。当前项目通过它依次传递 progress、delta、
final，以及发生异常时的 error。

【线程与队列的关系】
POST /query 和后台查询图运行在服务进程中的后台任务里，SSE 接口则读取共享队列。
task_id 相当于双方约定的“信箱编号”：后台按 task_id 投递，/stream/{task_id}
按同一个编号取信。队列保存在内存里，所以服务重启或换到另一个 worker 后无法保留。

【Python 学习点】
- ``BaseModel`` 用来描述请求体结构；FastAPI/Pydantic 会根据字段类型验证 JSON。
- ``Field(...)`` 描述模型字段，三个点表示请求中必须提供该字段。
- ``str(item.get("_id"))`` 把 MongoDB 的 ObjectId 转成字符串，才能被 JSON 序列化。
- 生成器函数使用 ``yield`` 逐条产生内容，StreamingResponse 会一边取一边发送。
"""
import json
import uuid

import uvicorn
from fastapi import FastAPI, Path, Body, BackgroundTasks
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, StreamingResponse

from atguigu.query_process.mian_graph import QueryMainGraphRunner
from atguigu.tool.mongo_tool import clear_history, get_recent_message
from atguigu.tool.task_utils import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, get_q, \
    TASK_STATUS_FAILED, put_data, get_task_info, get_data

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    """最简单的健康检查：能返回 msg=ok 就说明 FastAPI 服务正在响应。"""
    return {"msg":"ok"}

@app.delete("/history/{session_id}")
def delete_history(
        session_id: str = Path(..., description="会话ID"),
):
    """删除指定会话在 MongoDB 中的全部历史消息。

    session_id 来自 URL 路径。浏览器通常把它保存在 localStorage 中，所以页面刷新后
    仍能继续使用同一个会话标识。
    """
    clear_history(session_id)
    return {"msg":"ok"}

@app.get("/history/{session_id}")
def get_history(
        session_id: str = Path(..., description="会话ID"),
):
    """读取最近历史，转换成可序列化数据后按时间从旧到新返回。

    ``get_recent_message`` 返回最多 10 条消息，并且最新消息在前。这里用字典展开
    保留原字段，再把 ``_id`` 覆盖为字符串：MongoDB 的 ObjectId 不能直接被标准
    JSON 编码。最后根据 ts（时间戳）升序排列，前端就能顺序回显对话。
    """
    history_list = get_recent_message(session_id)
    # **item 把原字典中的字段展开到新字典；后面显式写 "_id" 会覆盖原值。
    history_list = [
        {
            **item,
            "_id": str(item.get("_id")),
        }
        for item in history_list
    ]
    return {
        # sorted 不传 reverse 时按升序排列，即旧的在前、新的在后。
        "items": sorted(history_list, key=lambda x:x.get("ts")),
    }
    # return JSONResponse(
    #     content={"history_list": history_list},
    # )

class BodyParams(BaseModel):
    """POST /query 请求体中的两个必填字段。"""

    query: str = Field(...,description="用户问题")
    session_id: str = Field(...,description="会话id")


# 后台任务
def run_main_graph(session_id, original_query, task_id):
    """
    在后台执行查询图，并把总体状态和节点进度写入 SSE 队列。

    查询图开始时把任务标为 processing，并写一条 progress；图成功完成后改为
    completed，再写一条 progress。各节点自己的进度由 NodeBase.__call__ 负责。
    """
    init_state = {
        # task_id 让节点找到同一个队列；session_id 和问题由主体确认节点读取。
        "session_id": session_id,
        "original_query": original_query,
        "task_id": task_id,
    }
    try:
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        # 状态变化后立刻复制一份当前任务信息放入队列，让前端收到开始进度。
        put_data(task_id, "progress", get_task_info(task_id))

        QueryMainGraphRunner.create_and_run(init_state)

        update_task_status(task_id, TASK_STATUS_COMPLETED)
        put_data(task_id, "progress", get_task_info(task_id))

    except Exception as e:
        update_task_status(task_id, TASK_STATUS_FAILED)
        # 注意：这里放入的是异常对象 e，不是字符串。generate_data 后面要用
        # json.dumps 序列化整个 data，而异常对象通常不能直接转成 JSON；
        # 真正发生异常时，SSE 生成器可能在发送 error 事件时再次抛错。
        put_data(task_id, "error", {"error":e})
        raise




@app.post("/query")
def query(
        background_tasks: BackgroundTasks,
        body: BodyParams = Body(...,description="请求体参数")
):
    """
    创建一次问答任务，并在响应发出后运行查询图。

    BodyParams 已由 FastAPI 根据请求 JSON 构造，因此这里可以直接读取 body.query
    和 body.session_id。返回响应只包含 task_id，前端随后连接 /stream/{task_id}。
    """
    query = body.query
    session_id = body.session_id
    task_id = str(uuid.uuid4())
    # get_q 会把 task_id 对应的队列创建出来。必须在注册后台任务前完成，
    # 否则后台代码第一次 put_data 时可能还找不到队列。
    get_q(task_id)
    background_tasks.add_task(run_main_graph,session_id=session_id, original_query=query, task_id=task_id)

    return {"task_id":task_id,"msg":"收到，开始造数据"}



def generate_data(task_id):
    """
    SSE 事件生成器：不断读取队列，并把每条消息转换为 SSE 文本。

    输出格式（每条事件两行 + 空行）：
        event: progress|delta|final|error
        data: <json 字符串>

    ``get_data(task_id)`` 在队列暂时为空时会阻塞等待。while True 没有内置的结束
    条件，也没有在这里检测客户端断开；实际生命周期主要依赖客户端关闭连接后，
    Web 服务器取消这个生成器。

    json.dumps 把 Python 字典转换成 JSON 字符串；如果 data 中包含异常对象等
    不可序列化值，这一步会抛出 TypeError。
    """
    while True:
        data = get_data(task_id)
        yield f"event: {data.get('event')}\n"
        yield f"data: {json.dumps(data.get('data'))}\n\n"

@app.get("/stream/{task_id}")
def stream(
        task_id: str = Path(...,description="任务ID"),
):
    """把生成器包装成持续响应。

    ``media_type="text/event-stream"`` 告诉浏览器这是 SSE 流。StreamingResponse
    不会等待生成器全部结束才发送，而是每 yield 一段就向客户端写出这一段。
    """
    return StreamingResponse(generate_data(task_id), media_type="text/event-stream")




# ============================================================================
# 【总结】
# 1. POST /query 只负责创建 task_id、队列和后台任务；真正耗时的检索与生成在后台
#    执行，浏览器不必等普通 HTTP 请求一直保持到答案生成完。
# 2. SSE 接口把内存队列中的事件持续推给前端。同一个 task_id 是后台写、前端读以及
#    节点进度追踪之间的共同关联键。
# 3. progress 表示流程状态，delta 表示回答文本增量，final 表示结束并可能带图片。
#    如果发生异常，代码尝试发送 error 事件。
# 4. 当前异常分支把 Exception 对象塞进 data，而 SSE 层需要 json.dumps。这个值通常
#    无法序列化，因此错误通知在序列化阶段本身也可能失败。
# 5. 队列和任务状态都保存在单进程内存中。generate_data 的 while True 也没有主动
#    结束条件，客户端断开后的生成器处理和资源清理依赖服务器行为。
# ============================================================================


if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001
    )
