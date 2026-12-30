import uvicorn
from fastapi import FastAPI
from starlette.responses import JSONResponse, FileResponse

app = FastAPI(
    title="学生管理系统相关接口",
    description="里面包含增删改查",
    version="1.0",
)

# todo 一、返回json ********************
@app.get("/returnjson")
def returnjson():
    # return {"hello": "world"}  # 其实是一个返回json响应的简写
    return JSONResponse(
        content={"hello": "world"},
        status_code=200,
        # 响应头是给浏览器看的
        headers={"Content-Type": "application/json"},
        media_type="application/json",
    )
# 注意：这个简写智能在接口函数中使用，只能在路由装饰器装饰的函数上使用

# todo 二、返回文件
@app.get("/download")
def download():
    return FileResponse(
        path=r"/Users/sunday/Documents/atguigu/test/kb_RAG/test/testfastapi/OIP.png",
        media_type="image/png",
        headers={
            "Content-Disposition":"attachment; filename=OIP.png"
        }
    )


if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
