from pathlib import Path

import uvicorn
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles

app = FastAPI(
    title="学生管理系统相关接口",
    description="里面包含增删改查",
    version="1.0",
)

# 当前文件目录
BASE_DIR = Path(__file__).parent
print("当前文件目录：",BASE_DIR)
static_dir = BASE_DIR / "static"

# 挂载静态文件
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/getdata")
def get_data():
    return {"msg":"我爱杨幂"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )