"""文档切分节点：把 Markdown 切成适合检索的小片段（chunk）。

【在导入流程中的位置】
node_md_img 处理完图片后得到一份 Markdown；
本节点把它切成多个 chunk；
后面的 node_item_name_recognition、node_bge_embedding、node_import_milvus
会继续给每个 chunk 补充主体名、向量，并写入 Milvus。

【为什么要切分？】
1. 文档太长，不能整篇变成一个向量；拆成小段后，检索更精确。
2. 如果直接按 300 字硬切，可能会把一个标题和它的正文拆开，
   或者把 HTML 表格从中间切断，导致内容失去意义。
所以这里采用“两步切分”：
    第一步：按 Markdown 标题做“粗切”，保证每个章节是完整的语义单元；
    第二步：章节仍然太长时，再按段落、句子和长度做“细切”。

【三个核心步骤】
1. get_md_content()     读取 Markdown，统一换行符；
2. get_section_list()   按 Markdown 标题切成 chapter/section；
3. get_final_chunk_list() 对过长的 section 继续切分，生成最终的 chunk 列表。

【输出的 chunk 长什么样？】
每个 chunk 是一个字典，例如：
    {
        "title": "## 电阻测量",                  # 所属章节标题
        "content": "## 电阻测量\\n\\n正文内容……",  # 标题 + 正文
        "file_title": "万用表RS-12的使用",        # 整份文档的标题
        "part": 1                                 # 0 表示未切分；>=1 表示第几片
    }

【小贴士：什么是换行符】
Windows 的换行通常是 "\\r\\n"，Linux/Mac 通常是 "\\n"。
如果统一成 "\\n"，后面按 "\\n" 切行时就不会在行尾多出一个 "\\r"。
"""
import json
import re
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from atguigu.import_process.base import NodeBase
from atguigu.import_process.state import ImportGraphState
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger


class NodeDocumentSplit(NodeBase):
    """按标题结构和文本长度切分 Markdown 文档。"""

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        # 第 1 步：读取 Markdown 内容，得到 (文档标题, 全文)。
        file_title, md_content = self.get_md_content(state)

        # 第 2 步：按 Markdown 标题粗切，得到多个 section。
        section_list = self.get_section_list(file_title, md_content)

        # 第 3 步：对太长的 section 继续切分，生成最终的 chunk 列表。
        final_chunk_list = self.get_final_chunk_list(file_title, section_list)

        # 下面是当初调试时用来把切分结果保存成 JSON 的代码，目前被注释掉了。
        # 学习时可以取消注释观察结果，但注意这里是本机绝对路径，
        # 换电脑或换文档时需要改成自己的路径（或者直接删掉这段）。
        # logger.info(json_format(final_chunk_list))
        # with open(r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/split_chunk_json","w",encoding="utf-8") as f:
        #     # json.dump 直接把对象写进文件；json.dumps 返回字符串。
        #     f.write(json_format(final_chunk_list))

        return {
            "chunks": final_chunk_list,
        }

    def get_final_chunk_list(self, file_title: str, section_list):
        """对过长的 section 做二次切分，生成最终的 chunk 列表。

        参数：
            file_title：整份文档的标题（不是章节标题）
            section_list：get_section_list() 的粗切结果

        判定规则：
            1. 去掉标题后正文不超过 300 字：不切，part=0；
            2. 正文里含 HTML 表格 <table：不切，part=0，避免破坏表格结构；
            3. 其他情况：用 RecursiveCharacterTextSplitter 切分，part 从 1 开始编号。

        part 字段含义：
            0     表示这一段没有被切分
            1、2、3…… 表示切分后的第几片
        """
        # 变量名 spliter 少写了一个 t，大概是 splitter 的笔误；不影响运行。
        spliter = RecursiveCharacterTextSplitter(
            # 分隔符按顺序尝试：优先在段落和换行处切，再尝试中文标点，最后是空格。
            separators=["\n\n", "\n", "。", "！", "？", "；", "!", "?", ";", " "],
            # 每片大约 300 个字符（注意单位是字符，不是 token）。
            chunk_size=300,
            # 相邻两片保留 50 字重叠，避免刚好切断一句话后两边都缺上下文。
            chunk_overlap=50,
        )

        final_chunk_list = []

        for section in section_list:
            title = section.get("title")
            content = section.get("content")
            # 如果内容以 "#" 开头，说明第一行是 Markdown 标题，先去掉标题行，只拿正文判断长度。
            # 这里用 len(title) + 2 来跳过标题和后面的两个换行；
            # 如果标题后没有空行，这个写法会多删一个正文字符，是原实现的一个小假设。
            real_content = content[len(title) + 2:] if content.startswith("#") else content

            # 正文很短，不需要继续切，part 记为 0。
            if len(real_content) <= 300:
                final_chunk_list.append({
                    # **section 是字典解包：把原字典里的 title/content/file_title 展开到新字典中。
                    **section,
                    "part": 0,
                })
                continue

            # 含 HTML 表格时也不切。表格一旦被截断，HTML 标签就不完整了，
            # 所以宁可让这个 chunk 长一些，也要保持结构完整。
            if "<table" in real_content:
                final_chunk_list.append({
                    **section,
                    "part": 0,
                })
                continue

            # enumerate(..., start=1) 会同时给出序号和元素，这里序号从 1 开始。
            for idx, split_chunk_text in enumerate(spliter.split_text(real_content), start=1):
                final_chunk_list.append({
                    "title": title,
                    # 在每片正文前重新拼上章节标题，让这一片单独拿出来也有上下文。
                    "content": title + "\n\n" + split_chunk_text,
                    # 这里是整份文档的标题，来自函数参数，不是 section 里的章节标题。
                    "file_title": file_title,
                    "part": idx,
                })
        return final_chunk_list

    def get_section_list(self, file_title: str, md_content: str):
        """按 Markdown 标题把文档粗切成若干 section。

        难点在于：代码块里也会出现 “# 注释” 这样的行，但它不是标题。
        因此这里逐行扫描，并用 is_in_block 记录“当前是否在代码围栏内”：
        只有不在代码块里时，符合标题格式的行才会被当成新章节的开始。

        思路：
        - 记下每个标题出现的行号 start_index；
        - 遇到下一个标题时，把 [上一个标题, 当前标题) 之间的行切出来，作为一个 section；
        - 循环结束后，把最后一个标题到文件末尾的内容补上。

        已知边界：
        - 只识别 ATX 标题，也就是 “# 标题” 这种写法（# 后必须有空格）；
        - 不识别 “标题下一行写 === / ---” 的 Setext 标题，也不识别 “#标题”；
        - 如果文档第一行就是标题，会先产生一个空 section，标题记为“无标题”。
        """
        # split("\n") 按换行把字符串切成列表，每个元素是一行。
        split_line_list = md_content.split("\n")

        # 用两个变量表示“是否在代码围栏内”的状态。
        is_in_block = False
        marker = None  # 记录开围栏的标记，例如 "```" 或 "~~~~"

        # 正则：行首的 3 个及以上反引号，或 3 个及以上波浪号。
        # 小提示：这个正则只有第一个分支有捕获组，所以 `~~~` 围栏匹配到的 group(1) 是 None。
        # 对标准写法来说够用，但判断闭合时不会校验波浪号的数量。
        code_pattern = r"^(`{3,})|(~{3,})"

        # 匹配 Markdown 标题，例如 "## 安全标识"。
        # 拆开看：^ 行首；\s* 任意空白；#{1,6} 1~6 个 #；\s+ 至少一个空白；.+ 标题文字。
        title_pattern = r'^\s*#{1,6}\s+.+'
        start_index = 0  # 当前 section 的起始行号

        # 先临时保存“按行组成的小列表”，后面再拼成字符串。
        temp_section_list = []

        # enumerate 同时给出下标 idx 和这一行的内容 split_line。
        for idx, split_line in enumerate(split_line_list):
            # strip() 去掉首尾空白，避免行首有空格时漏判代码围栏。
            split_line = split_line.strip()
            # re.match 从字符串开头尝试匹配，匹配成功返回 Match 对象，失败返回 None。
            match = re.match(code_pattern, split_line)
            if match:
                if not is_in_block:
                    # 目前不在代码块中：遇到围栏说明代码块开始。
                    is_in_block = True
                    marker = match.group(1)  # group(1) 取出第一个括号里匹配到的内容
                else:
                    # 已在代码块中：只有新围栏和开围栏的 marker 相同才闭合。
                    if marker == match.group(1):
                        is_in_block = False
                        marker = None

            # 只有在代码块外，并且这一行符合标题正则时，才当作新章节。
            if not is_in_block and re.match(title_pattern, split_line):
                # 切片 [start_index:idx] 包含 start_index，不包含 idx（左闭右开）。
                temp_list = split_line_list[start_index:idx]
                temp_section_list.append(temp_list)
                start_index = idx  # 当前标题行成为下一个 section 的起点

        # 循环结束后，最后一个标题到文件末尾的内容还没有被收集，这里补上。
        temp_section_list.append(split_line_list[start_index:])

        section_list = []
        for temp_section in temp_section_list:
            # join() 用换行把若干行重新拼成一个字符串。
            content = '\n'.join(temp_section)
            # 如果内容以 "#" 开头，把第一行当作章节标题；否则记为“无标题”。
            title = temp_section[0] if content.startswith("#") else "无标题"
            section_list.append({
                "title": title,
                "content": content,
                "file_title": file_title,
            })
        return section_list

    def get_md_content(self, state: ImportGraphState) -> tuple[str, str]:
        """从磁盘读取 Markdown 文件，并统一换行符。

        返回 (file_title, md_content)。

        注意：这里没有直接使用 state 里的 md_content，而是重新打开文件读取。
        这样做以磁盘上的最新内容为准，但会多一次文件读取操作。

        换行符统一非常重要：Windows 的 "\\r\\n" 如果不处理，
        按 "\\n" 切行后每一行末尾会残留 "\\r"，标题正则就可能匹配失败。
        """
        md_path = state.get("md_path")
        file_title = state.get("file_title")

        if not md_path:
            logger.error("md_path不能为空")
            raise Exception("md_path不能为空")

        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            logger.error("md_path文件不存在")
            raise Exception("md_path文件不存在")

        if not file_title:
            logger.error("文件标题不能为空")
            raise Exception("文件标题不能为空")

        with open(md_path_obj, "r", encoding="utf-8") as f:
            md_content = f.read()

        if not md_content:
            logger.error("文件内容不能为空")
            raise Exception("文件内容不能为空")

        # 把 Windows/旧 Mac 的换行都统一成 "\n"。
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        return file_title, md_content


if __name__ == '__main__':
    # 单独调试本节点：直接指向图片处理后的 _new.md。
    # 注意：这里的路径是本机示例路径，换环境时需要改成自己的文件。
    node = NodeDocumentSplit()
    init_state = {
        "md_path": r"/Users/sunday/Documents/atguigu/test/kb_RAG/output/万用表RS-12的使用/pdf_万用表RS-12的使用_new.md",
        "file_title":"万用表RS-12的使用"
    }
    result = node(init_state)
    logger.info(json_format(result))


# ============================================================================
# 【总结】
# 1. 两级切分：先按标题粗切（保持语义完整），再按长度细切（控制单块大小）。
# 2. 粗切的关键是 is_in_block 状态开关：它保证代码块里的 "# 注释" 不会被当成标题。
# 3. 细切的三条规则：
#       - 正文不超过 300 字：不切
#       - 含 HTML 表格：不切
#       - 其余：按段落/标点切分，相邻片重叠 50 字
# 4. 每片 content 都重新带上章节标题，这样单独看这一片也能知道它在讲什么。
# 5. 区分两个标题：
#       file_title：整份文档的标题，例如 "万用表RS-12的使用"
#       title：某一章节的标题，例如 "## 电阻测量"
# 6. 原实现中的几个细节/小问题（本例没有改代码）：
#       - 变量名 spliter 少了一个 t；
#       - 代码围栏正则对 "~~~" 没有捕获数量，闭合时不会校验波浪号个数；
#       - 去掉标题时固定用 len(title)+2，隐含假设标题后有两个换行；
#       - 开头如果是标题，会多出一个 title 为“无标题”、content 为空的 section；
#       - import json、typing.Any 目前未使用；调试落盘路径是写死的本机路径。
# 7. 下游：本节点返回 chunks，后续节点会继续往每个 chunk 里补充 item_name、
#    dense_vector、sparse_vector 和 id。
# ============================================================================
