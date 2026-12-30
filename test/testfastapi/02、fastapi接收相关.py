import shutil
import uuid

import uvicorn
from fastapi import FastAPI, Path, Body, UploadFile
from fastapi.params import Query, File, Depends
from pydantic import BaseModel, Field

from starlette.requests import Request

app = FastAPI(
    title="学生管理系统相关接口",
    description="里面包含增删改查",
    version="1.0",
)

# todo 一、接收路径参数
# 只要是路径参数，就必须传递
@app.get("/testpath/{id}/{name}")
def test_path(
        id: int = Path(..., description="学生id", gt=0, lt=1000),  # ...代表必传
        # id: int,  # 如果不写Path限定也必须传递id
        # id: int = 100,  # 如果这么些就不是路径参数，只是普通函数的一个形参
        name: str = Path(description="学生姓名", max_length=100),
):
    return {"id": id, "name": name}


# todo 二、接收查询参数
@app.get("/testquery")
def testquery(
        id: int, # 如果这样写，代表必传
        name: str = Query(...,description="姓名"),
        age: int = Query(...,description="年龄", gt=18),
        # height: int = 175,  # 形参默认值，代表这个参数可以不传
        # height: int = Query(...,description="身高"),  # ...代表必须传递
        height: int = Query(default=176,description="身高"),  # default代表默认值，可传可不传
):
    return {"id":id, "name":name, "age":age, "height":height}


# todo 三、请求体参数

class BodyParams(BaseModel):
    id: int = Field(...,description="编号")
    name: str = Field(...,description="姓名")
    age: int = Field(...,description="年龄")

@app.post("/testbody")
def testbody(
        # body_params: dict = Body(...,description="请求体参数"),
        body_params: BodyParams = Body(...,description="请求体参数"),
):
    print(body_params, type(body_params))
    return {"id":body_params.id, "name":body_params.name, "age":body_params.age}


# todo 四、接收混合参数

class UserInfo(BaseModel):
    username: str = Field(...,description="用户名")
    password: str = Field(...,description="密码")

# @app.post("/testmix/{id}")
# def testmix(
#         id: int = Path(...,description="用户id",gt=0,lt=1000),
#         name: str = Query(...,description="姓名",max_length=100),
#         age: int = Query(...,description="年龄",gt=18),
#         user: UserInfo = Body(...,description="请求体参数")
# ):
#     return {"id":id, "name":name, "age":age, "user":user}



# todo 五、接收混合参数02

# 定义普通类
class Kvparams:
    def __init__(self,id:int,name:str,age:int):
        self.id = id
        self.name = name
        self.age = age

@app.post("/testmix/{id}")
def testmix(
        kv_params: Kvparams = Depends(Kvparams),
        user: UserInfo = Body(...,description="请求体参数")
):
    return {"id":kv_params.id, "name":kv_params.name, "age":kv_params.age, user:user}

# Depends是fastapi的一个依赖注入，他是一个函数或者类，


# todo 五、请求头信息
# 一般都是通过头信息传递校验所需要的token session cookie，主要是用来做免登陆
@app.get("/testheader")
def testheader(request: Request):
    token = request.headers.get("token")
    host = request.headers.get("host")
    accept = request.headers.get("accept")
    return {"token":token, "host":host, "accept":accept}




# todo 六、接收文件（文件上传）*************
# 上传接口当中主要就是两大步：1、暂存文件到本地， 2、转储文件到服务器 minio
@app.post("/upload")
def upload_file(
        file: UploadFile = File(...,description="上传的文件"),
):
    print(file.file)
    print(file.filename)
    print(file.size)
    print(file.content_type)
    print(file.headers)
    # 1、暂存文件到本地
    # print(str(uuid.uuid1()))
    file_name = str(uuid.uuid1())[:9] + file.filename
    with open(file.filename, "wb") as f:
        shutil.copyfileobj(file.file, f, 1024*1024)

    return {"file_name":file_name,"msg":"上传成功","url":"http://minio"}





if __name__ == '__main__':
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
