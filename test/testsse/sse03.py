from pydoc import describe

import uvicorn
from fastapi import FastAPI, Body, Query
from pydantic import BaseModel, Field
from starlette.background import BackgroundTasks
from asyncio import sleep
from asyncio import Queue  #异步队列

from starlette.middleware.cors import CORSMiddleware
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

async def make_data(query,sessionid):
    if sessionid not in q_dict:
        q_dict[sessionid] = Queue()
    q = q_dict.get(sessionid)
    await q.put({"event": "progress", "data": "我爱杨幂"})
    await q.put({"event": "progress", "data": "我爱赵丽颖"})
    await q.put({"event": "progress", "data": "我爱刘诗诗"})
    await q.put({"event": "progress", "data": "我爱迪丽热巴"})
    await q.put({"event": "progress", "data": "我爱刘亦菲"})
    await q.put({"event": "final", "data": "我不爱了！"})



class BodyParams(BaseModel):
    sessionid: str = Field(..., description="用户标识")
    query: str = Field(..., description="用户问题")

@app.get("/sse02")
def sse02(
        background_tasks: BackgroundTasks,
        body_params: BodyParams = Body(...,description="请求体参数"),
):
    sessionid = body_params.sessionid
    query = body_params.query
    background_tasks.add_task(make_data,query,sessionid)
    return {"msg":"收到，开始造数据"}

@app.get("/handlesse02")
def handlesse02(
    sessionid: str = Query(...,description="用户标识"),
):
    async def generate():
        while sessionid not in q_dict:
            await sleep(1)
        q = q_dict.get(sessionid)
        while True:
            try:
                data = await q.get()
                i = 10 / 0
                yield f"event: {data.get("event")}\n"
                yield f"data: {data.get("data")}\n\n"
                await sleep(1)
            except Exception as e:
                yield f"event: error\n"
                yield f"data: {e}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")





if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
