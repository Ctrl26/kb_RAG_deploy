"""MinIO 客户端工具：创建客户端、初始化存储桶，并设置访问权限。

MinIO 是对象存储服务，可以理解为“专门存放文件（图片、文档等）的服务器”。
本项目用它保存 Markdown 中引用的图片。

【这个文件做什么】
第一次调用 get_minio_client() 时，会按顺序完成三件事：
1. 创建 Minio 客户端，连接 MinIO 服务；
2. 检查存储桶（bucket，类似一个文件夹/容器）是否存在，不存在就创建；
3. 给桶设置访问策略：上传、删除需要账号密钥，读取图片允许匿名访问。

【为什么第 3 步很重要？】
MinIO 新建的桶默认是私有的，匿名访问图片会返回 403 AccessDenied。
但 node_md_img 写入 Markdown 的图片地址是“无签名的直链”：
    http://{endpoint}/{bucket}/{upload_dir}/{image_name}
只有桶策略允许匿名读取对象，浏览器才能直接打开这个地址。

（另一种做法是生成预签名 URL，但那种链接带签名并且会过期，不适合长期写进文档。）
"""

import json

from minio import Minio

from atguigu.config.config import MinioConfig
from atguigu.tool.logger import logger

# 单例：模块级变量先设为 None，表示还没有创建客户端。
minio_client = None


def get_minio_client():
    """获取全局唯一的 MinIO 客户端；第一次调用时会完成初始化。"""
    # 要修改模块级变量 minio_client，需要使用 global 声明。
    global minio_client
    if minio_client is None:
        # try/except 用来捕获初始化过程中的异常：
        # 先记录日志，再用 raise 把异常继续向上抛出，让调用方知道初始化失败。
        try:
            minio_client = Minio(
                endpoint=MinioConfig.minio_endpoint,  # 地址格式是 host:port，不带 http://
                access_key=MinioConfig.minio_access_key,
                secret_key=MinioConfig.minio_secret_key,
                # secure=False 表示使用 HTTP；如果改成 True，则使用 HTTPS。
                secure=False,
            )

            # 确保桶存在。bucket_exists 检查是否存在，make_bucket 负责创建。
            bucket_name = MinioConfig.minio_bucket_name
            if not minio_client.bucket_exists(bucket_name):
                minio_client.make_bucket(bucket_name)

            # bucket policy 是一份 JSON 格式的权限规则。
            # 这里的效果是：任何人都可以读取对象，但没有授予写入、删除等权限；
            # 上传和删除仍由带 access_key/secret_key 的客户端完成。
            policy = {
                "Version": "2012-10-17",  # IAM 策略语言版本，固定写法
                "Statement": [
                    {
                        # 第 1 条：允许查询桶所在区域、列举桶内对象。
                        # Effect=Allow 表示允许；没有列出的操作默认不允许。
                        "Effect": "Allow",
                        "Principal": {"AWS": "*"},  # * 表示所有人，包括匿名用户
                        "Action": ["s3:GetBucketLocation", "s3:ListBucket"],
                        # 桶级资源写桶名即可，结尾不要再加 /*
                        "Resource": f"arn:aws:s3:::{bucket_name}",
                    },
                    {
                        # 第 2 条：允许读取桶内对象的内容，浏览器显示图片靠这条。
                        "Effect": "Allow",
                        "Principal": {"AWS": "*"},
                        "Action": "s3:GetObject",
                        # 对象级资源需要写成 bucket/*，* 代表桶里的任意对象
                        "Resource": f"arn:aws:s3:::{bucket_name}/*",
                    },
                ],
            }
            # set_bucket_policy 要求传入 JSON 字符串，不能直接传 Python 字典，
            # 所以要用 json.dumps() 先转换。
            minio_client.set_bucket_policy(bucket_name=bucket_name, policy=json.dumps(policy))
            # 下面这一行重新给局部变量 policy 赋值，但后面没有再使用它，
            # 属于多余语句；保留是为了不修改原代码，阅读时忽略即可。
            policy = json.dumps(policy)
        except Exception as e:
            logger.error(f"初始化minio_client失败{e}")
            raise e

    return minio_client


# ============================================================================
# 【总结】
# 1. 本文件属于工具层，主要调用方是 node_md_img.upload_image()。
# 2. 初始化流程：判断单例 -> 创建客户端 -> 确保桶存在 -> 设置桶策略 -> 返回实例。
# 3. 权限设计的核心是“写入要认证，读取可匿名”：
#       - 匿名可读：GetObject（读对象）、ListBucket / GetBucketLocation（桶级查询）
#       - 匿名不可写：策略里没有 PutObject / DeleteObject，默认拒绝
#       - 上传、删除仍使用 .env 里的 access_key / secret_key
# 4. ARN 写法要注意：
#       桶级：arn:aws:s3:::bucket
#       对象级：arn:aws:s3:::bucket/*
#    写错通常不会报错，而是访问时出现 403。
# 5. 常见坑：
#       - set_bucket_policy 需要 JSON 字符串，不是 dict；
#       - 单例只在当前进程内有效，修改策略后需要重启进程；
#       - 不要直接 `from ... import minio_client`，那样拿到的可能还是 None，
#         应该调用 get_minio_client()。
# ============================================================================
