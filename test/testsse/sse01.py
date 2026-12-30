import time
import uvicorn
from fastapi import FastAPI, Query
from starlette.background import BackgroundTasks
from starlette.middleware.cors import CORSMiddleware
from queue import Queue  # 同步队列

from starlette.responses import StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

q_dict = {}

def make_email(session_id):
    # 根据session_id造队列，每个用户都用自己的队列
    if session_id not in q_dict:
        q_dict[session_id] = Queue()

    q = q_dict.get(session_id)
    q.put("第一封邮件")  # put一次只能放一个
    q.put("第二封邮件")
    q.put("第三封邮件")
    q.put("第四封邮件")
    q.put("第五封邮件")
    q.put(None)  # 结束标识


@app.get("/sse01")
def sse01(
        background_tasks: BackgroundTasks,
        session_id: str = Query(...,description="用户标识id",max_length=32)
):
    # todo 2、服务端就开始执行backgroundtask当中造邮件的函数，造的邮件全部放在队列当中
    background_tasks.add_task(make_email, session_id)
    return {"msg":"收到，开始造邮件"}


# todo 4、服务端需要写sse回复接口，流式返回，流式返回就是把一个生成器对象返回
# todo 5、生成器函数当中就是从queue_dict当中获取自己session_id的队列，从队列当中一个一个yield
def generate_email(session_id):
    # 这里要判断队列是否存在，不存在可能还没创建好，因为这里的代码和后台任务代码是同时走的，所以可以等会儿，如果这个id是错的，最好再加上超时时间
    while session_id not in q_dict:
        time.sleep(1)

    q = q_dict.get(session_id)
    while True:
        msg = q.get()  # get一次只能拿一个
        time.sleep(1)
        yield f"data: {msg}\n\n"  # 如果生成器在sse中使用，name必须这么写，这是sse规范，不写不报错但是拿不到数据
        if msg is None:
            break



@app.get("/handlesse")
def handlesse(
        session_id: str = Query(...,description="用户的标识")
):

    # 这个就是sse的处理请求逻辑，最终在这里返回流式响应
    return StreamingResponse(generate_email(session_id), media_type="text/event-stream")







if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )