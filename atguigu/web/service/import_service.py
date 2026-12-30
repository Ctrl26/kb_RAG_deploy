"""文件导入服务的 FastAPI 入口，默认端口为 8000。

当前文件面向 ``web/page/import.html`` 提供两个 HTTP 接口：

- ``POST /upload``：接收上传文件，先暂存到本地，再上传到 MinIO，最后启动后台
  导入任务并立即返回 task_id；
- ``GET /status/{taskId}``：根据 task_id 返回总体状态、运行中/已完成节点和各节点耗时。

【为什么不让上传请求等待整条流程】
PDF 解析、图片摘要、切分、向量化都需要较长时间。如果都放在一次 HTTP 请求里，
浏览器和连接会一直等到最后。这里先用较短的 upload_file 完成文件接收，然后把
较慢的导入图交给 ``BackgroundTasks``；接口先返回 task_id，页面再定时轮询状态。

【一次导入的时间线】
1. 浏览器向 /upload 发送文件；
2. upload_file 生成 UUID 作为 task_id；
3. 文件保存到本地 output/年月日/ 目录；
4. 再上传一份到 MinIO 的 upload_file/年月日/ 路径；
5. 记录 upload_file 这个“虚拟节点”的完成状态和耗时；
6. 把 run_main_graph 交给 BackgroundTasks；
7. 响应返回 task_id 后，后台线程执行完整的 LangGraph 导入图；
8. 页面轮询 /status/{taskId}，看到 completed 或 failed 后结束。

【FastAPI 基础】
- ``app = FastAPI(...)`` 创建 Web 应用；
- ``@app.post("/upload")`` / ``@app.get(...)`` 把函数注册为对应路径的接口；
- 函数参数中的 ``UploadFile``、``BackgroundTasks`` 由 FastAPI 自动准备；
- ``CORSMiddleware`` 处理跨域访问限制。当前允许所有来源，适合本地学习环境，
  实际公开部署时要按业务收紧。

【Python 学习点】
- ``with open(..., "wb") as f`` 以二进制写模式打开文件，离开代码块时自动关闭；
- ``shutil.copyfileobj`` 分块复制上传对象的内容，第三个参数是每块大小；
- ``Path(a) / b`` 用路径对象拼接目录和文件名；
- ``uuid.uuid4()`` 生成几乎不会重复的随机标识，用来区分每次后台任务。
"""
import shutil
import uuid
import time
from datetime import datetime
from pathlib import Path

import fastapi
import uvicorn
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from starlette.middleware.cors import CORSMiddleware

from atguigu.config.config import MinioConfig, AppConfig
from atguigu.import_process.main_graph import MianGraphRunner
from atguigu.tool.logger import logger
from atguigu.tool.minio_client_tool import minio_client, get_minio_client
from atguigu.tool.task_utils import update_task_status, TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, \
    TASK_STATUS_FAILED, add_running_task, add_done_task, add_node_duration, get_task_info

# 创建 FastAPI 应用。title 和 description 会出现在自动生成的接口文档中。
app = FastAPI(
    title="掌柜智库-导入API",
    description="此文档是掌柜智库导入流程的API接口说明"
)

# 注册跨域中间件。当前允许任意来源、任意方法和请求头，配置较宽松。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许的源
    allow_credentials=True,  # 允许携带cookie
    allow_methods=["*"],  # 允许的请求方法
    allow_headers=["*"],  # 允许的请求头
)

def run_main_graph(task_id, local_dir, local_file_path):
    """
    在后台运行完整的导入图，并维护任务的总体状态。

    参数：
    task_id：与 /upload 返回给前端的任务标识相同；
    local_dir：节点保存中间产物的目录；
    local_file_path：已经保存到本地的待导入文件路径。

    初始化 state 后，MianGraphRunner 会把该字典传给每个节点并收集节点返回的
    新字段。任务整体状态由 task_utils 维护：开始前设为 processing，成功设为
    completed，异常则设为 failed。
    """
    init_state = {
        # task_id 让节点基类找到本次任务；其余两个路径字段供导入节点读写文件。
        "local_dir": local_dir,
        "local_file_path": local_file_path,
        "task_id": task_id,
    }

    try:
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        # create_and_run 会新建 runner，注册节点和边，编译并执行整张图。
        result = MianGraphRunner.create_and_run(init_state)
        update_task_status(task_id, TASK_STATUS_COMPLETED)
    except:
        # 裸 except 会捕获所有普通异常。这里只把总体状态改成 failed，然后重新抛出；
        # 因为没有打印异常，具体失败原因需要从节点自己的日志中追踪。
        update_task_status(task_id,TASK_STATUS_FAILED)
        raise



@app.post("/upload")
def upload_file(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...)
):
    """
    接收文件：保存到本地并转存 MinIO，然后立即返回 task_id。

    UploadFile 是 FastAPI 对上传内容的封装，``file.file`` 是可以读取的文件对象，
    ``file.filename`` 是浏览器提交的原始文件名。``File(...)`` 中的三个点表示该参数
    必填，并由 FastAPI 创建参数说明。

    BackgroundTasks 会在响应发出后执行传入的任务，所以重流程不会阻塞本次响应。
    上传阶段没有放在 try/except 中；如果本地保存或 MinIO 上传失败，这个虚拟节点
    可能停留在 running 状态，而不会进入后台 run_main_graph。
    """
    task_id = str(uuid.uuid4())
    # upload_file 不是导入图中的节点，但把它也记进进度列表，前端可以显示上传状态。
    add_running_task(task_id, "upload_file")
    start_time = time.time()

    # 目录目前写死为项目 output 下的当天日期，部署到其他电脑时需要修改。
    upload_dir_path = Path(AppConfig.upload_root) / datetime.now().strftime('%Y%m%d')
    upload_dir_path_obj = Path(upload_dir_path)
    if not upload_dir_path_obj.exists():
        # 父目录不存在时一起创建；如果目录已存在，也不抛出错误。
        upload_dir_path_obj.mkdir(parents=True, exist_ok=True)

    # file.file 是二进制流；"wb" 以二进制写入，不会尝试做文本编码。
    # 第三个参数 1MB 表示每次最多复制一块，避免把整个文件一次读入内存。
    with open(upload_dir_path_obj / file.filename, "wb") as f:
        shutil.copyfileobj(file.file, f,1024*1024)

    # fput_object 从本地路径读取文件并上传到 MinIO 指定对象名。
    # 这里上传到 upload_file/年月日/文件名，和后续图片上传路径互不冲突。
    minio_client = get_minio_client()
    minio_client.fput_object(
        bucket_name=MinioConfig.minio_bucket_name,
        object_name=f"upload_file/{datetime.now().strftime('%Y%m%d')}/{file.filename}",
        file_path=str(upload_dir_path_obj / file.filename),
    )

    # 记录这个虚拟节点的完成状态和从开始到现在的耗时。
    add_done_task(task_id, "upload_file")
    end_time = time.time()
    add_node_duration(task_id, "upload_file", end_time - start_time)

    # add_task 注册后台调用，但不在这里同步执行。响应发出后，FastAPI 再运行它。
    background_tasks.add_task(run_main_graph, task_id, upload_dir_path, str(upload_dir_path_obj / file.filename))

    return {"task_id": task_id}


@app.get("/status/{taskId}")
def get_status(
        taskId: str = fastapi.Path(...,description="任务id"),
):
    """根据任务 ID 返回当前状态、运行/完成节点列表和节点耗时。

    ``{taskId}`` 是路径参数，名字必须和函数参数 taskId 一致。fastapi.Path(...)
    为接口文档提供必填说明。
    """
    return get_task_info(taskId)



# ============================================================================
# 【总结】
# 1. upload_file 负责快速接收文件，run_main_graph 负责执行较慢的导入图。
#    BackgroundTasks 让 HTTP 响应和导入计算分开，页面不需要一直等一次请求结束。
# 2. task_id 同时是任务追踪键：上传阶段把 upload_file 记入状态，后台图执行时各节点
#    又通过 task_id 写入自己的运行/完成情况和耗时。
# 3. 状态数据保存在 task_utils 的内存结构中。重启服务、使用多个 worker 时，不同
#    进程无法共享这些状态；需要跨进程或持久保存时就要换外部存储。
# 4. 上传目录写死了当前电脑的绝对路径；上传阶段的异常也没有更新虚拟节点状态。
# 5. run_main_graph 中把图结果赋给 result，但之后没有使用。图执行本身已把数据写进
#    Milvus/MongoDB，所以这里不需要消费 result 才能完成导入。
# ============================================================================


# 7. 启动项目
if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
