"""PDF 转 Markdown 的旧版实现：已废弃，仅供对照学习。

当前正式流程使用的是 ``node_pdf_to_md.py``。这个文件保留了重构前的写法，
方便比较“把步骤都写在一个方法里”和“拆成多个小方法”有什么区别。

旧版和新版解决的是同一类任务，但实现细节并不完全相同：
1. 本文件把校验、上传、轮询、下载解压都写在 ``process`` 中；
   新版把四段工作拆成了多个方法。
2. 旧版生成的 Markdown 文件名是 ``pdf_{原文件名}.md``；
   新版生成的是 ``{原文件名}.md``。
3. 旧版轮询成功后会 ``print(url)`` 再 ``break``；新版让单独的方法返回 URL。

【为什么不能把本文件注册进流程】
它的类名 ``NodePDFToMD`` 和节点名 ``node_pdf_to_md`` 都与现行文件相同。
Python 导入时同名对象可能互相覆盖，LangGraph 中也会出现节点身份冲突。
因此本文件只适合阅读和对照，不应被其他模块导入。

【Python 学习点】
- ``if __name__ == "__main__":``：只有直接运行本文件时才执行调试入口；被其他文件
  import 时不会自动运行。
- ``try/except``：把可能失败的轮询请求包起来，出现异常后等待并重试。
- ``Path``：用对象表示文件路径，``/`` 可以拼接子路径，``.name``、``.stem``
  分别取得带后缀和不带后缀的文件名。
- ``with open(...) as f``：打开文件，并在离开代码块时自动关闭，即使中间出错。
- ``if not path.exists()``：先检查路径是否存在，避免在错误位置创建或删除文件。
"""

import shutil
import time
import zipfile
from pathlib import Path

from atguigu.config.config import MineruConfig
from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.logger import logger


class NodePDFToMD(NodeBase):
    """旧版 PDF 转 Markdown 节点：把四个处理步骤都放在 process 中。"""

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        # 第一步：校验 PDF 文件和输出目录。
        # 先确认 PDF 存在，后面上传时才不会才发现路径写错。
        pdf_path = state.get("pdf_path")
        local_dir = state.get("local_dir")

        if not pdf_path:
            logger.error("PDF路径必须存在")
            raise ValueError("PDF路径必须存在")
        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            logger.error("PDF路径必须存在")
            raise ValueError("PDF路径必须存在")

        if not local_dir:
            logger.error("输出的目录路径必须存在")
            raise ValueError("输出的目录路径必须存在")

        local_dir_obj = Path(local_dir)
        if not local_dir_obj.exists():
            # parents=True：父目录不存在时也自动创建。
            # exist_ok=True：目录已经存在时不抛异常。
            local_dir_obj.mkdir(parents=True, exist_ok=True)

        # 第二步：向 MinerU 申请上传地址，再把 PDF 文件 PUT 到对应地址。
        # requests 在函数内部导入，只有执行到这里才会真正需要这个依赖。
        import requests

        # token 用于在 Authorization 请求头中证明调用方身份。
        token = MineruConfig.mineru_token
        url = "https://mineru.net/api/v4/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": f"{pdf_path_obj.name}", "data_id": "abcd"}
            ],
            "model_version": "vlm"
        }
        file_path = [pdf_path]
        response = requests.post(url, headers=header, json=data)
        if response.status_code != 200:
            logger.error(f"上传文件请求失败{response.status_code}")
            raise Exception(f"上传文件请求失败{response.status_code}")

        result = response.json()
        if result["code"] != 0:
            logger.error("上传文件请求成功，但是获取数据失败")
            raise Exception(f"上传文件请求成功，但是获取数据失败")

        # 响应中的 file_urls 是预签名上传地址。它们和 files 列表按位置对应，
        # 下面的循环用同一个下标 i 取得文件路径和上传地址。
        batch_id = result["data"]["batch_id"]
        urls = result["data"]["file_urls"]

        # "rb" 表示以二进制方式读取文件。上传 PDF 不能经过文本编码转换。
        # 当前代码没有检查 urls 和 file_path 的长度是否相同，完全依赖下标对齐。
        for i in range(0, len(urls)):
            with open(file_path[i], "rb") as f:
                res_upload = requests.put(urls[i], data=f)
                if res_upload.status_code == 200:
                    logger.info(f"{urls[i]}文件上传成功")
                else:
                    logger.warning(f"{urls[i]}文件上传失败")

        # 第三步：反复查询批处理状态，直到 MinerU 返回完成的 zip 下载地址。
        # 这里再次导入 requests，不会产生新的包，只是让这个名字在当前作用域可用。
        import requests

        token = MineruConfig.mineru_token
        # 这行没有改变值，只是再次写出 batch_id，方便从这个位置往下阅读。
        batch_id = batch_id
        url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }

        # 累计失败等待时间大约到 120 秒时抛出超时异常。
        total_time = 120
        current_time = 0

        while True:
            # time.time() 返回当前时间戳，用前后差值估算这一次循环花费的时间。
            start_time = time.time()
            try:
                res = requests.get(url, headers=header)
                if res.status_code != 200:
                    logger.error("获取压缩包url请求失败")
                    raise Exception("获取压缩包url请求失败")

                result = res.json()
                if result["code"] != 0:
                    logger.error("获取压缩包url请求成功，但是获取数据失败")
                    raise Exception("获取压缩包url请求成功，但是获取数据失败")

                data = result.get("data").get("extract_result")[0]
                if data.get("state") != "done":
                    logger.error("获取数据成功，但是没有拿到最终正确结果")
                    raise Exception("获取数据成功，但是没有拿到最终正确结果")

                # 这里把查询状态的 url 覆盖成了 zip 下载地址。变量名没有变，
                # 但它指向的内容从“轮询接口”变成了“压缩包地址”，阅读时要留意。
                url = data.get("full_zip_url")
                print(url)
                break
            except Exception as e:
                # 任何异常都会走这里：等待 2 秒后继续轮询。
                # current_time 累加的是每次循环中“从开始到抛出异常”的时间；
                # time.sleep(2) 发生在计时之外，所以实际等待时间不止 120 秒。
                time.sleep(2)
                end_time = time.time()
                current_time += (end_time - start_time)
                if current_time > total_time:
                    raise Exception("请求超时")
                continue

        # 第四步：下载 zip，解压，再把其中的 full.md 改成目标文件名。
        import requests

        res = requests.get(url)
        if res.status_code != 200:
            # 这里只记录错误，没有 raise；后面仍会继续把响应内容写到文件。
            logger.error("下载md压缩包请求失败")

        content = res.content

        # Path 对象使用 / 拼接子路径，f"{stem}.zip" 根据 PDF 名生成压缩包名。
        zip_file_path_obj = local_dir_obj / f"{pdf_path_obj.stem}.zip"
        with open(zip_file_path_obj, "wb") as f:
            f.write(content)

        unzip_file_dir_obj = local_dir_obj / f"{pdf_path_obj.stem}"

        # 如果上次已经解压过，就先删除旧目录，避免旧文件与本次文件混在一起。
        if unzip_file_dir_obj.exists():
            shutil.rmtree(unzip_file_dir_obj)

        unzip_file_dir_obj.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_file_path_obj, "r") as zip_file:
            zip_file.extractall(unzip_file_dir_obj)

        # 与新版的关键差异：改名为 pdf_{stem}.md（新版是 {stem}.md）
        old_md_path_obj = unzip_file_dir_obj / "full.md"
        new_md_path_obj = old_md_path_obj.with_name(f"pdf_{pdf_path_obj.stem}.md")
        old_md_path_obj.rename(new_md_path_obj)

        # encoding="utf-8" 让中文内容按 UTF-8 解码，避免使用系统默认编码产生乱码。
        with open(new_md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()

        return {
            "md_path": str(new_md_path_obj),
            "md_content": md_content
        }


if __name__ == '__main__':
    # 直接运行本文件时，会用固定的本地 PDF 路径调用一次完整流程。
    node = NodePDFToMD()
    init_state = {
        "pdf_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用.pdf",
        "local_dir": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output"
    }
    result = node(init_state)
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 这个文件展示了“过程式写法”：整个任务按顺序写在一个 process 方法里。
#    新版把它拆成多个方法，是为了让每一步更容易阅读、复用和单独验证。
# 2. 旧版轮询时把 url 从接口地址改成了 zip 地址，还使用 print 输出结果；
#    这两种做法不算错误，但会让变量含义变化，也让调用方不易取得返回值。
# 3. 旧版即使下载状态码不是 200，也只记录日志并继续读取响应的 content。
#    阅读或复用这段代码时，不能把它当作已经严格处理了下载失败。
# 4. 最需要注意的是同名冲突：本文件与现行 node_pdf_to_md.py 的类名和节点 name
#    都相同，因此它只能作旧版参考，不能同时导入并注册到同一张图中。
# ============================================================================
