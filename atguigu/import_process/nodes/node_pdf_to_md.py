"""PDF 转 Markdown 节点：调用 MinerU 云端服务解析 PDF。

【在流程中的位置】
如果 node_entry 判断上传的是 PDF，就会先执行本节点；
本节点把 PDF 转成 Markdown 和图片目录后，再把 md_path 交给 node_md_img 处理图片。

【MinerU 的调用过程】
MinerU 的解析是异步任务，需要分三步：
1. 上传文件清单：POST /api/v4/file-urls/batch，拿到 batch_id 和预签名上传地址；
2. 把 PDF 文件 PUT 到预签名地址（文件内容走这个地址上传）；
3. 反复查询解析进度：GET /api/v4/extract-results/batch/{batch_id}；
   当 state 变成 "done" 后，拿到 full_zip_url，下载并解压结果。

解压后会得到一个 full.md，本节点把它重命名为 {PDF 文件名}.md，
这样下游 node_md_img 就可以按约定处理。

【输入 state】
    pdf_path   必填，PDF 文件的完整路径
    local_dir  必填，输出目录（压缩包和解压文件都放在这里）

【输出（部分 state）】
    md_path    转换后的 Markdown 文件路径（字符串）
    md_content 转换后的 Markdown 全文

【Python 小贴士】
- requests 用来发送 HTTP 请求；import 放在函数内部也能工作，只是每次调用都会执行导入。
- with open(...) as f 会在代码块结束时自动关闭文件，不需要手动 f.close()。
- Path / "子路径" 是 pathlib 的写法，等价于在目录后面拼接一个子路径。
"""

import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from atguigu.config.config import MineruConfig
from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.logger import logger


class NodePDFToMD(NodeBase):
    """调用 MinerU 将 PDF 转换成 Markdown。"""

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        """执行完整转换流程：校验路径 -> 上传 -> 等待结果 -> 下载并解压。

        每个步骤都拆成了独立方法，方便单独阅读、调试和复用。
        """
        # 第 1 步：检查输入路径，准备输出目录。
        local_dir_obj, pdf_path, pdf_path_obj = self.check_pdf_path(state)

        # 第 2 步：上传 PDF 到 MinerU，得到本次任务的 batch_id。
        batch_id = self.upload_pdf(pdf_path, pdf_path_obj)

        # 第 3 步：轮询任务状态，直到解析完成并拿到结果压缩包的下载地址。
        url = self.get_md_zip_url(batch_id)

        # 第 4 步：下载并解压 zip，整理文件名，读取 Markdown 内容。
        md_content, new_md_path_obj = self.handle_zip_to_md(local_dir_obj, pdf_path_obj, url)

        # 只返回本节点需要写回 state 的字段；
        # Path 对象不能直接 JSON 序列化，所以 md_path 转成 str。
        return {
            "md_path": str(new_md_path_obj),
            "md_content": md_content,
        }

    def handle_zip_to_md(self, local_dir_obj: Path, pdf_path_obj: Path, url) -> tuple[Path, str]:
        """下载并解压 MinerU 结果，然后读取 Markdown 内容。

        返回 (Markdown 全文, 新的 Markdown 文件 Path 对象)。

        如果目标解压目录已经存在，会先删除再重建。
        这样同一份 PDF 重复导入时，不会残留上一次解析产生的旧图片。
        """
        import requests
        # 发送 HTTP GET 请求下载 zip。响应内容保存在 res.content 中（bytes 类型）。
        res = requests.get(url)
        if res.status_code != 200:
            logger.error("下载md压缩包请求失败")
            # 注意：这里只记录日志，没有 raise。
            # 如果下载失败，后面的 ZipFile 很可能会报错；阅读代码时要知道这一点。
        content = res.content

        # 把内存中的 zip 内容写入磁盘。
        # "wb" 表示二进制写入模式（二进制数据不能使用文本模式 "w"）。
        zip_file_path_obj = local_dir_obj / f"{pdf_path_obj.stem}.zip"
        with open(zip_file_path_obj, "wb") as f:
            f.write(content)

        # 解压目录，例如 output/万用表RS-12的使用/
        unzip_file_dir_obj = local_dir_obj / f"{pdf_path_obj.stem}"

        # 如果目录已经存在，先递归删除，保证每次都是全新的结果。
        if unzip_file_dir_obj.exists():
            shutil.rmtree(unzip_file_dir_obj)

        # parents=True：父目录不存在时也一并创建；
        # exist_ok=True：目录已存在时不报错。
        unzip_file_dir_obj.mkdir(parents=True, exist_ok=True)

        # 打开压缩包，并解压到指定目录。
        with zipfile.ZipFile(zip_file_path_obj) as zip_file:
            zip_file.extractall(unzip_file_dir_obj)

        # MinerU 输出的 Markdown 固定叫 full.md，这里改成和 PDF 同名的 .md。
        # with_name 只生成一个新的 Path 对象（文件名改变、目录不变），
        # rename() 才会真正修改磁盘上的文件名。
        old_md_path_obj = unzip_file_dir_obj / "full.md"
        new_md_path_obj = old_md_path_obj.with_name(f"{pdf_path_obj.stem}.md")
        old_md_path_obj.rename(new_md_path_obj)

        with open(new_md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()
        return md_content, new_md_path_obj

    def get_md_zip_url(self, batch_id):
        """轮询 MinerU 的解析结果，直到状态变成 done，返回结果 zip 的下载地址。

        重试逻辑：
        - 每一轮都会请求一次接口；
        - 请求失败、业务码不对、任务未完成时，都会进入 except 分支；
        - 等待 2 秒后重试；
        - 累计耗时超过 120 秒后，抛出“请求超时”异常。

        注意：计时从每轮开始到 sleep 结束，所以这 120 秒包含每轮 2 秒的等待时间。
        """
        import requests

        token = MineruConfig.mineru_token  # MinerU 的 API 密钥
        # 下面这行把形参 batch_id 又赋给了同名变量，实际没有改变任何值。
        # 属于原代码中的多余写法，保留是为了不改动业务代码。
        batch_id = batch_id
        url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
        # 请求头：告诉服务器请求体是 JSON，并携带 Bearer Token 做身份认证。
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }

        total_time = 120  # 最多等待 120 秒
        current_time = 0  # 已经累计的耗时

        # while True 会一直循环，直到 return（成功）或 raise（超时）才退出。
        while True:
            start_time = time.time()
            try:
                res = requests.get(url, headers=header)
                # HTTP 状态码 200 表示请求成功。其他状态码统一当作失败重试。
                if res.status_code != 200:
                    logger.error("获取压缩包url请求失败")
                    raise Exception("获取压缩包url请求失败")

                # res.json() 把响应体（JSON 字符串）解析成 Python 字典。
                result = res.json()
                # code 是 MinerU 的业务状态码，0 表示业务成功。
                if result["code"] != 0:
                    logger.error("获取压缩包url请求成功，但是获取数据失败")
                    raise Exception("获取压缩包url请求成功，但是获取数据失败")

                # extract_result 是列表（因为接口支持批量上传）。
                # 本项目一次只上传一个 PDF，所以取列表第一项即可。
                data = result.get("data").get("extract_result")[0]
                if data.get("state") != "done":
                    # 任务还没解析完，主动抛异常，进入下面的 except 分支等待重试。
                    logger.error("获取数据成功，但是没有拿到最终正确结果")
                    raise Exception("获取数据成功，但是没有拿到最终正确结果")

                # 解析完成，拿到结果压缩包的地址并返回，函数结束。
                url = data.get("full_zip_url")
                return url
            except Exception as e:
                # 上面任何一种失败都会走到这里：
                # 先等待 2 秒，再累计本轮耗时，判断是否超时。
                time.sleep(2)
                end_time = time.time()
                # 注意：end_time 是在 sleep 之后取的，所以这里累计的时间包含等待的 2 秒。
                current_time += (end_time - start_time)
                if current_time > total_time:
                    raise Exception("请求超时")
                continue

    def upload_pdf(self, pdf_path: str, pdf_path_obj: Path):
        """把 PDF 上传到 MinerU，返回本次任务的 batch_id。

        流程：
        1. POST 文件清单，服务器返回 batch_id 和一批预签名上传地址（file_urls）；
        2. 用 PUT 把本地 PDF 内容上传到对应的预签名地址。

        预签名 URL 已经自带授权信息，上传时不需要再添加 Authorization 请求头。
        """
        import requests
        token = MineruConfig.mineru_token
        url = "https://mineru.net/api/v4/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        # 请求体：声明要上传哪些文件，以及使用哪种解析模型。
        data = {
            "files": [
                # data_id 是调用方自定义的 ID，这里写死为 "abcd"；
                # 如果以后真正批量上传多个文件，需要注意改成不同的值。
                {"name": f"{pdf_path_obj.name}", "data_id": "abcd"},
            ],
            "model_version": "vlm",
        }
        # 本地文件路径列表，与接口返回的 file_urls 一一对应（本项目只有一个）。
        file_path = [pdf_path]
        # json=data 会自动把字典转成 JSON，并设置对应的 Content-Type。
        response = requests.post(url, headers=header, json=data)
        if response.status_code != 200:
            logger.error(f"上传文件请求失败{response.status_code}")
            raise Exception(f"上传文件请求失败{response.status_code}")

        result = response.json()
        if result["code"] != 0:
            logger.error("上传文件请求成功，但是获取数据失败")
            raise Exception("上传文件请求成功，但是获取数据失败")

        batch_id = result["data"]["batch_id"]
        urls = result["data"]["file_urls"]

        # 逐个把本地文件 PUT 到对应的预签名地址。
        for i in range(0, len(urls)):
            # "rb" 表示以二进制只读方式打开文件，适合上传 PDF/图片等二进制文件。
            with open(file_path[i], "rb") as f:
                # 预签名 URL 已经包含授权信息，不要再传 Authorization 头。
                res_upload = requests.put(urls[i], data=f)
                if res_upload.status_code == 200:
                    logger.info(f"{urls[i]}文件上传成功")
                else:
                    # 注意：上传失败这里只记录 warning，没有 raise。
                    logger.warning(f"{urls[i]}文件上传失败")
        return batch_id

    def check_pdf_path(self, state: ImportGraphState) -> tuple[Path, str, Path]:
        """校验输入 PDF 和输出目录，返回 (目录 Path, PDF 路径字符串, PDF Path)。

        返回类型 tuple[Path, str, Path] 表示一个三元组：
        第 1 项是 Path，第 2 项是 str，第 3 项是 Path。
        """
        pdf_path = state.get("pdf_path")
        local_dir = state.get("local_dir")

        if not pdf_path:
            logger.error("PDF路径必须存在")
            raise ValueError("PDF路径必须存在")

        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            logger.error("PDF文件必须存在")
            raise ValueError("PDF文件必须存在")

        if not local_dir:
            logger.error("输出的目录路径必须存在")
            raise ValueError("输出的目录路径必须存在")

        local_dir_obj = Path(local_dir)
        if not local_dir_obj.exists():
            # 父目录不存在时一起创建；目录已存在时不报错。
            local_dir_obj.mkdir(parents=True, exist_ok=True)
        return local_dir_obj, pdf_path, pdf_path_obj


if __name__ == '__main__':
    # 直接运行本文件时，用一份 PDF 完整走一遍上传、解析和下载流程。
    node = NodePDFToMD()
    init_state = {
        "pdf_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用.pdf",  # 要上传的文件路径
        "local_dir": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output",  # 转化后下载存储的路径
    }
    result = node(init_state)
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 本节点演示了调用外部 HTTP 接口的常见结构：
#       先校验输入 -> 上传文件 -> 轮询结果 -> 下载并保存；每个步骤单独一个方法。
# 2. MinerU 的三段式调用：
#       POST file-urls/batch -> PUT 到预签名 URL -> GET 轮询结果 -> 下载 zip。
# 3. 轮询时的重试与超时：
#       while True + try/except，每轮失败后 sleep(2)，累计耗时超过 120 秒就抛异常。
# 4. 幂等处理：解压前先删除旧目录，避免重复导入时残留旧图片。
# 5. 当前实现中需要注意的地方：
#       - handle_zip_to_md 下载失败时只记日志，仍会继续尝试解压；
#       - upload_pdf 上传文件失败时只记 warning，仍会返回 batch_id；
#       - get_md_zip_url 的 120 秒计时包含每轮 2 秒等待，且任何异常都会触发重试；
#       - data_id 写死为 "abcd"，批量上传时会有冲突风险；
#       - from typing import Any 没有使用。
# 6. node_pdf_to_md_backup.py 是改造前的旧版写法，保留用于对照，不参与主流程。
# ============================================================================
