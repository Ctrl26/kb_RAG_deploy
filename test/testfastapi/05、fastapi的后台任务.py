import time

import uvicorn
from fastapi import FastAPI, BackgroundTasks

app = FastAPI(
    title="学生管理系统相关接口",
    description="里面包含增删改查",
    version="1.0",
)

def task(n,name):
    for i in range(n):
        print(f"我爱{name}")
        time.sleep(1)

@app.get("/testbackgroundtasks")
def testbackgroundtasks(backgroundtasks: BackgroundTasks):
    backgroundtasks.add_task(task,100,name="刘诗诗")
    return {"msg":"我爱杨幂"}


if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )