"""Markdown 图片处理节点：给图片生成 AI 摘要并上传到 MinIO。

【在流程中的位置】
node_pdf_to_md / node_entry 产出 Markdown 后，由本节点处理其中的图片；
处理完成的 _new.md 会交给 node_document_split 继续切分。

为什么需要处理图片？
原始的 Markdown 里可能只有：
    ![图片](images/xxx.jpg)
这种本地路径只有在原机器上才能打开，而且没有说明图片内容。
本节点把它变成：
    ![AI 生成的中文摘要](http://MinIO地址/……/xxx.jpg)
这样后续文本检索能理解图片大意，浏览器也能直接展示图片。

【处理流程】
1. get_md_content()              读取 Markdown 全文；
2. get_image_with_content_list() 找到被引用图片及其前后 200 字上下文；
3. get_image_with_summary_list() 把图片和上下文交给视觉模型生成摘要；
4. upload_image()                把图片上传到 MinIO，得到可访问的 URL；
5. replace_md_content()          用“摘要 + URL”替换原图片引用，写出 _new.md。

【输入 / 输出】
输入：state["md_path"]，指向 Markdown 文件；它所在目录下应该有 images/ 文件夹。
输出：
    md_content：替换后的 Markdown 内容
    md_path：新文件路径，例如 .../xxx_new.md

【文件会放在哪里？】
    本地：output/{stem}/images/          原始图片
    本地：output/{stem}/{stem}_new.md    替换后的 Markdown
    MinIO：{MINIO_IMG_DIR}/{日期}/{stem}/{图片名}

【Python 小贴士】
本节点会用到几个常见库：
    base64  —— 把二进制图片编码成字符串，方便放进模型请求；
    re      —— 正则表达式，用来查找和替换 Markdown 中的图片语法；
    deque   —— 双端队列，这里用来做限流的时间窗口；
    pathlib —— 用对象的方式处理文件路径。
"""

import base64
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from langchain.chat_models import init_chat_model
from minio.deleteobjects import DeletedObject

from atguigu.config.config import LLMConfig, MinioConfig
from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.logger import logger
from atguigu.tool.minio_client_tool import get_minio_client


class NodeMDImg(NodeBase):
    """为 Markdown 图片生成摘要、上传对象存储，并改写图片链接。"""

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        # 第 1 步：读取 Markdown 全文，同时拿到 Path 对象。
        md_content, md_path_obj = self.get_md_content(state)

        # Markdown 和 images/ 位于同一目录，例如：
        #   output/万用表RS-12的使用/万用表RS-12的使用.md
        #   output/万用表RS-12的使用/images/
        # md_path_obj.parent 是所在目录，"/" 用来拼接子路径。
        image_dir_obj = md_path_obj.parent / "images"
        if not image_dir_obj.exists():
            logger.warning("md文件没有图片引用")
            # 没有图片就原样返回内容；state 里原来的 md_path 保持不变。
            return {
                "md_content": md_content,
            }

        # os.listdir 返回目录下所有文件名组成的列表。
        image_name_list = os.listdir(image_dir_obj)
        if not image_name_list:
            logger.warning("md文件没有图片引用")
            return {
                "md_content": md_content,
            }

        # 第 2 步：只处理“在 Markdown 中被引用”的图片，并收集上下文。
        image_with_context_list = self.get_image_with_content_list(
            image_dir_obj, image_name_list, md_content
        )

        # 第 3 步：调用视觉模型生成图片摘要。
        image_with_summary_list = self.get_image_with_summary_list(image_with_context_list)

        # 第 4 步：上传图片到 MinIO，拿到可访问的 URL。
        image_with_summary_url_list = self.upload_image(image_with_summary_list, md_path_obj)

        # 第 5 步：替换 Markdown 中的图片引用，并保存为 _new.md。
        md_content, new_md_path = self.replace_md_content(
            image_with_summary_url_list, md_content, md_path_obj
        )

        return {
            "md_content": md_content,
            "md_path": new_md_path,
        }

    def replace_md_content(self, image_with_summary_url_list, md_content, md_path_obj: str):
        """把本地图片引用替换为“AI 摘要 + MinIO URL”，并写入新文件。

        例如：
            ![图片](images/a.jpg)
        会被替换成：
            ![AI 生成的图片摘要](http://minio.../a.jpg)

        为什么 re.sub 的替换内容用 lambda 而不是直接写字符串？
        因为 re.sub 会把替换字符串里的反斜杠、\\1 等当成“分组引用”。
        如果摘要里恰好包含这些字符，可能报错或替换出错误内容。
        传函数时，函数返回的字符串会被当作普通文本，不做特殊解释。
        """
        for image_with_summary_url in image_with_summary_url_list:
            # 构造正则：匹配 Markdown 图片语法 ![...](...文件名...)。
            # re.escape 会把文件名中的 .、+ 等正则特殊字符转义，避免被误当作正则符号。
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_with_summary_url["image_name"]) + r"\)")
            # pattern.sub(替换函数, 原文本) 会把所有匹配到的位置替换掉。
            md_content = pattern.sub(
                lambda _: f"![{image_with_summary_url.get("summary")}]({image_with_summary_url.get("url")})",
                md_content
            )

        # 生成新文件名：在原文件名后加 _new，例如 说明书.md -> 说明书_new.md。
        # md_path_obj.parent / md_path_obj.stem 得到不带后缀的路径，再拼上 _new.md。
        new_md_path = f"{md_path_obj.parent / md_path_obj.stem}_new.md"
        # "w" 是文本写入模式，encoding="utf-8" 保证中文正常写入。
        with open(new_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        return md_content, new_md_path

    def upload_image(self, image_with_summary_list, md_path_obj):
        """上传图片到 MinIO，并给每条记录补上可访问的 URL。

        MinIO 中的存放路径：
            {MINIO_IMG_DIR}/{YYYYMMDD}/{文档名}/{图片名}

        幂等处理：
        上传前先按前缀列出同一天、同一文档下的旧对象并删除，
        这样同一天重复运行不会积累重复图片。
        （因为前缀里包含日期，昨天的图片不会被清理，跨天重复运行会保留旧文件。）
        """
        # datetime.now().strftime('%Y%m%d') 生成类似 20261228 的日期字符串。
        # md_path_obj.stem 是不带扩展名的文档名。
        upload_dir = f"{MinioConfig.minio_img_dir}/{datetime.now().strftime('%Y%m%d')}/{md_path_obj.stem}"
        bucket_name = MinioConfig.minio_bucket_name
        # 必须调用函数获取客户端；直接导入模块级 minio_client 可能拿到 None。
        minio_client = get_minio_client()

        # 先删除旧图片，保证重复执行不产生重复文件。
        # list_objects 返回一个生成器（惰性返回），遍历时才会真正列出对象。
        old_image_generator = minio_client.list_objects(
            bucket_name=bucket_name,
            prefix=upload_dir,
            recursive=True,
        )
        # 删除接口要求传入 DeletedObject 对象的列表。
        # 列表推导式把每个旧对象转换成 DeletedObject。
        delete_object_list = [
            DeletedObject(old_image.object_name)
            for old_image in old_image_generator
        ]

        # remove_objects 同样返回惰性生成器，必须遍历才会真正执行删除。
        errors = minio_client.remove_objects(
            bucket_name=bucket_name,
            delete_object_list=delete_object_list,
        )
        for error in errors:
            logger.warning(f"删除图片有误：{error}")

        # 逐个上传图片，并拼出访问地址。
        image_with_summary_url_list = []
        for image_with_summary in image_with_summary_list:
            # fput_object：把本地文件上传到指定对象路径。
            minio_client.fput_object(
                bucket_name=bucket_name,
                object_name=upload_dir + "/" + image_with_summary.get("image_name"),
                file_path=image_with_summary.get("image_path"),
            )
            # 拼出不带签名的直链。
            # 这个链接能被浏览器直接打开的前提是：桶策略允许匿名读取（见 minio_client_tool.py）。
            url = f"http://{MinioConfig.minio_public_endpoint}/{bucket_name}/{upload_dir}/{image_with_summary.get('image_name')}"
            # **image_with_summary 把原字典展开，再增加 url 字段。
            image_with_summary_url_list.append({
                **image_with_summary,
                "url": url,
            })
        return image_with_summary_url_list

    def get_image_with_summary_list(self, image_with_context_list):
        """逐张调用视觉模型，为图片生成不超过 50 字的中文摘要。

        限流（避免请求太快超过接口限制）：
        用一个长度为 30 的双端队列保存最近 30 次调用时间，
        形成“60 秒滑动窗口”：
        - 每次调用前，把 60 秒前的时间戳从左边弹出；
        - 如果队列里已经有 30 个时间戳，说明 60 秒内已经调用了 30 次，
          先等待到最早那次调用已满 60 秒，再发起新请求。

        【什么是双端队列 deque？】
        deque 是“两头都能进出”的队列：
            append()  从右边加入
            popleft() 从左边取出
        设置 maxlen=30 后，元素超过 30 个时，最左边的旧元素会自动被挤掉。
        """
        dq = deque(maxlen=30)

        # init_chat_model 创建大模型客户端。
        # model_provider="openai" 表示按 OpenAI 兼容协议调用，实际模型配置在 .env 中。
        llm = init_chat_model(
            model=LLMConfig.vl_model,
            model_provider="openai",
            api_key=LLMConfig.vl_api_key,
            base_url=LLMConfig.vl_api_base,
            temperature=LLMConfig.llm_default_temperature
        )

        image_with_summary_list = []
        for image_with_context in image_with_context_list:
            current_time = time.time()

            # 把已经超过 60 秒的旧时间戳清掉。
            # dq[0] 是队列最左边、也就是最早的时间戳。
            while dq and current_time - dq[0] > 60:
                dq.popleft()

            # 队列满了，说明 60 秒内已经调用了 30 次，需要等到最早一次满 60 秒。
            if len(dq) == dq.maxlen:
                need_wait_time = 60 - (current_time - dq[0])
                if need_wait_time > 0:
                    time.sleep(need_wait_time)

                # 等待结束后重新获取时间，并再次清理过期时间戳。
                current_time = time.time()
                while dq and current_time - dq[0] > 60:
                    dq.popleft()

            dq.append(current_time)

            # 把图片读成二进制，再用 base64 编码成字符串。
            # 这样图片就能以内联数据的形式放进请求，而不需要先暴露一个可访问的 URL。
            with open(image_with_context["image_path"], "rb") as f:
                image_data = f.read()
                base64_data = base64.b64encode(image_data).decode(
                    "utf-8"
                )

            # messages 是大模型接口要求的消息列表。
            # content 可以是列表：图片部分用 image_url，文字部分用 text。
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                # data URL 必须带 "data:image/jpeg;base64," 前缀，
                                # 否则模型无法识别这是内联的图片数据。
                                "url": f"data:image/jpeg;base64,{base64_data}"
                            },
                        },
                        {"type": "text",
                            "text":
                            f"""这是一张图片，图片上文部分为"{image_with_context.get("pre_text")}"，
                            下文部分为"{image_with_context.get("post_text")}"，
                            请用中文简要总结这张图片的摘要,字数在50字以内。"""},
                    ],
                },
            ]

            # llm.invoke() 发送消息并等待模型返回；res.content 是模型回答的文本。
            res = llm.invoke(input=messages)
            image_with_summary_list.append({
                "image_name": image_with_context.get("image_name"),
                "image_path": image_with_context.get("image_path"),
                "summary": res.content,
            })
        return image_with_summary_list

    def get_image_with_content_list(self, image_dir_obj, image_name_list, md_content):
        """收集每张“被 Markdown 引用”的图片及其上下文。

        步骤：
        1. 过滤掉不支持的文件后缀（图片目录里可能混有其他文件）；
        2. 在 Markdown 中查找 `![...](...文件名)` 形式的引用；
           找不到说明图片没有被正文使用，跳过；
        3. 用 match.span() 取得引用在文本中的起止位置，
           截取前后各 200 个字符作为上下文。

        为什么要带上上下文？
        只给模型看一张图片，有时很难判断它在讲什么；
        把图片前后的文字一起提供，摘要会更准确。
        """
        # 集合（set）适合做“是否属于其中”的判断，查找速度快。
        IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
        image_with_context_list = []
        for image_name in image_name_list:
            image_name_obj = Path(image_name)
            suffix = image_name_obj.suffix
            if suffix.lower() not in IMAGE_EXTENSIONS:
                logger.warning(f"{image_name}不是支持的图片格式")
                continue

            # 正则解释：
            #   !\[.*?\]  匹配 ![...]（图片的替代文字）
            #   \(.*?     匹配左括号及括号内前面的内容
            #   图片名     匹配文件名
            #   \)        匹配右括号
            # 其中的 .*? 是“非贪婪匹配”，尽量少匹配字符。
            pattern = re.compile(
                r"!\[.*?\]\(.*?" + re.escape(image_name) + r"\)"
            )

            # search() 在整段文本中查找第一个匹配项，找不到返回 None。
            match = pattern.search(md_content)
            if match is None:
                logger.warning(f"这张图片{image_name}没被引用")
                continue

            # span() 返回 (起始下标, 结束下标)。
            start, end = match.span()
            # 字符串切片 [a:b] 取下标 a 到 b 之前的内容。
            # max(..., 0) 和 min(..., len) 防止下标超出字符串范围。
            pre_text = md_content[max(start - 200, 0):start]
            post_text = md_content[end:min(end + 200, len(md_content))]

            image_with_context_list.append({
                "image_name": image_name,
                "image_path": str(image_dir_obj / image_name),
                "pre_text": pre_text,
                "post_text": post_text,
            })
        return image_with_context_list

    def get_md_content(self, state: ImportGraphState) -> tuple[str, Path]:
        """读取 Markdown 全文，返回 (内容字符串, Path 对象)。"""
        md_path = state.get("md_path")
        if not md_path:
            logger.error("md的路径必须存在")
            raise ValueError("md的路径必须存在")

        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            logger.error("md的文件必须存在")
            raise ValueError("md的文件必须存在")

        with open(md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()
        return md_content, md_path_obj


if __name__ == '__main__':
    # 直接运行本文件时，用一份已经由 MinerU 生成的 Markdown 做本地测试。
    node = NodeMDImg()
    init_state = {
        "md_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/pdf_万用表RS-12的使用.md"
    }
    result = node(init_state)
    logger.info(result)


# ============================================================================
# 【总结】
# 1. 本节点是一条五步流水线：
#       Markdown -> 图片与上下文 -> 图片摘要 -> MinIO URL -> 替换后的 _new.md
# 2. 多模态调用要点：图片需要 base64 编码，并加上 data:image/jpeg;base64, 前缀。
# 3. 限流：deque(maxlen=30) 保存最近 30 次调用时间，形成 60 秒滑动窗口。
# 4. 正则替换：re.escape() 防止文件名中的特殊字符影响正则；
#    用 lambda 作为替换函数，避免摘要中的反斜杠被 re.sub 当作特殊语法。
# 5. 幂等处理：上传前按 prefix 删除旧对象，但 prefix 包含当天日期，
#    因此只能清理同一天的旧图；跨天重跑会留下昨天的文件。
# 6. 当前实现中的一些细节/小问题：
#       - 图片类型前缀固定写成 image/jpeg，PNG、GIF 等也用这个前缀；
#       - 替换正则假设右括号紧跟在文件名后面，带 "title" 的 Markdown 图片语法匹配不到；
#       - URL 固定使用 http://，如果 MinIO 开启 HTTPS，这里也要同步修改；
#       - 文件顶部有一些未使用的导入（如 AnyStr、Iterable、json_format、base_url 等）；
#       - get_image_with_content_list 只匹配第一处引用。
# 7. 处理完后返回的新 md_path 指向 _new.md，node_document_split 会继续切分它。
# ============================================================================
