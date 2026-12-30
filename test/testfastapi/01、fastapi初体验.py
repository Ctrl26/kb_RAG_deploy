import uvicorn
from fastapi import FastAPI

app = FastAPI(
    title="学生管理系统相关接口",
    description="里面包含增删改查",
    version="1.0",
)

@app.get("/")
def index():
    return {"message":"ok"}  # 返回的是json


if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
