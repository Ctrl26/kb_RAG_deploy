# 第三步应用镜像：两个 FastAPI 共用这一个镜像，用不同启动命令区分
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
    TZ=Asia/Shanghai

WORKDIR /app

# 先装依赖（利用层缓存）
COPY deploy/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 复制业务代码
COPY atguigu /app/atguigu

# 运行时目录
RUN mkdir -p /app/uploads

CMD ["uvicorn", "atguigu.web.service.query_service:app", "--host", "0.0.0.0", "--port", "8001"]