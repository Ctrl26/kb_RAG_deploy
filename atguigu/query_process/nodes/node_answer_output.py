"""查询流程的最后一步：直接发送提示，或基于重排结果流式生成答案。

本节点接收两条不同路径：

1. 主体确认节点已经写出 answer。它表示需要让用户选择主体或重新提问，因此本节点
   不再调用回答模型，直接把这段文字作为 final 事件发送。
2. 主体已确认，三路召回、RRF、Rerank 都已完成。此时 answer 为空，需要把重排后的
   local/web 文档和历史对话拼成提示词，让 LLM 根据检索结果生成最终回答。

【生成答案时的处理顺序】
1. 将每条 reranked_doc 的标题、内容、URL、来源拼进上下文；
2. 将历史消息拼成 ``role:text`` 格式；
3. 把已确认主体、改写问题和上下文填入 ANSWER_PROMPT；
4. 调用 ``llm.stream`` 流式生成结果；
5. 每收到一小段文本，就发送一个 delta 事件，并累加到完整 answer；
6. 生成结束后，把 assistant 回答保存到 MongoDB；
7. 从候选正文的 Markdown 图片语法中提取 URL，去重后随 final 事件发送。

【为什么用 stream】
``invoke`` 会等模型生成完整答案后才返回，网页在这段时间看不到内容。
``stream`` 返回逐段产生的结果，代码每拿到一段就通过队列发给 SSE。前端可以先
拼接 delta，让用户看到答案逐渐出现；最后收到 final，表示流式输出结束。

【两种终点的 final】
- 直接回复分支：``{"answer": "请确认……"}``，前端不需要拼接 delta；
- 模型生成分支：文本已经通过多个 delta 发送，最后的 final 只携带
  ``{"image_urls": [...]}``，用于在回答末尾展示相关图片。

【图片提取】
重排节点的 content 中仍可能包含 Markdown 图片，例如
``![图片说明](http://.../a.jpg)``。正则 ``!\\[.*?\\]\\((.*?)\\)`` 会捕获括号里的
地址；``set`` 用来去掉重复 URL。由于 set 本身不保留稳定顺序，最终 image_urls
的顺序不保证与文档中首次出现的顺序相同。

【Python 学习点】
- ``re.compile`` 先编译正则，随后的 ``findall`` 可以重复使用它查找所有匹配。
- ``set()`` 是集合，成员不能重复；它的常见用途之一就是去重。
- ``for item in llm.stream(...)``：流式结果可以像普通可迭代对象一样逐项遍历。
- ``answer += item.content``：把每个增量片段接到已有字符串后面。
- ``save_chat_message(session_id=..., role=...)`` 使用关键字参数，参数名会直接
  写在调用处，阅读时比按位置传参更清楚。
"""
import re

from langchain.chat_models import init_chat_model

from atguigu.config.config import LLMConfig
from atguigu.config.prompt import ANSWER_PROMPT
from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.logger import logger
from atguigu.tool.mongo_tool import save_chat_message, get_recent_message
from atguigu.tool.task_utils import put_data


class NodeAnswerOutput(NodeBase):
    """直接回复用户，或者基于重排文档流式生成 RAG 答案。"""

    # 覆盖父类默认 name，供 LangGraph 注册和连接节点。
    name: str = "node_answer_output"

    def process(self, state: QueryGraphState):
        """
        根据 state 中的 answer 是否为真，选择直接发送或调用 LLM。

        返回值包含 message_id、完整 answer 和最新 history。
        走模型分支时，代码假定 reranked_docs、history、item_names 等字段都存在且
        类型正确；当前没有为 None 提供默认空列表。
        """
        # answer 非空表示主体确认节点已经准备好直接回复用户的文字。
        # get(默认值，key不存在时返回的值) ，空字符串在 if 中按“假”处理，因此会进入生成答案的分支。
        answer = state.get("answer", "")
        task_id = state.get("task_id")
        reranked_docs = state.get("reranked_docs")
        history_list = state.get("history")
        item_names = state.get("item_names")
        rewritten_query = state.get("rewritten_query")
        session_id = state.get("session_id")
        message_id = state.get("message_id")

        if answer:
            # 这里不需要再次调用 LLM：上游 NodeItemNameConfirm 已经生成并保存过
            # 这条 assistant 回复。本节点只负责把它作为结束事件推给前端。
            put_data(task_id, "final", {"answer":answer})
        else:
            # 根据配置创建聊天模型。这个模型负责阅读检索内容并组织最终回答。
            llm = init_chat_model(
                model=LLMConfig.llm_default_model,
                model_provider="openai",
                base_url=LLMConfig.openai_api_base,
                api_key=LLMConfig.openai_api_key,
                temperature=LLMConfig.llm_default_temperature
            )

            # 将重排后的每条候选转成一段带编号、标题、正文和来源的文本。
            # enumerate 的 start=1 让切片编号从 [切片1] 开始。
            context = ""
            for idx, chunk in enumerate(reranked_docs, start=1):
                chunk_str = (f"[切片{idx}]\n"
                             f"标题：{chunk.get("title")}\n"
                             f"内容：{chunk.get("content")}\n"
                             f"url: {chunk.get('url')}\n"
                             f"来源：{chunk.get('source')}\n"
                             )
                context += chunk_str  

            # state 中的 history 来自 MongoDB，当前仍然是最新消息在前。
            # 这里按原列表顺序拼接，没有转换成时间正序。
            history = ""
            for item in history_list:
                item_str = f"{item['role']}:{item['text']}\n"
                history += item_str

            # item_names 是字符串列表；join 用逗号把它们连成一个字符串。
            item_names_str = ",".join(item_names)

            # 重写问题已经包含历史指代信息，比 original_query 更适合单独理解。
            question = rewritten_query

            # format 会把模板中的命名占位符替换成上面准备的四段内容。
            prompt = ANSWER_PROMPT.format(context=context, question=question, item_names=item_names_str, history=history)

            # 这里采用最简单的长度保护：超过 12000 个字符就从尾部截掉。
            # 截断不考虑句子和模板结构，属于粗略的上下文长度限制。
            if len(prompt) > 12000:
                prompt = prompt[:12000]

            messages = [
                {"role":"user","content":prompt},
            ]

            # stream 不会一次返回全部内容，而是逐块产生响应对象。
            # 每次 item.content 是本次新增的一段文本。
            res = llm.stream(input=messages)
            for item in res:
                # 把增量内容放进该 task_id 对应的队列；SSE 循环会把它推给前端。
                put_data(task_id, "delta", {"delta":item.content})
                # 同时累加成完整文本，才能在生成结束后保存到数据库。
                answer += item.content

            # 只有真正生成出回答时才保存 assistant 消息。
            # 不传 message_id 会执行插入，所以这里得到的是新消息的 _id。
            if answer:
                message_id = save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=answer,
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                )

            # 模型流结束后，再从候选正文中提取图片地址。
            # 正则捕获 Markdown 图片语法中圆括号内的内容。
            seen = set()
            md_img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
            for i, doc in enumerate(reranked_docs):
                # 这里实际读取 content 字段，而不是名为 text 的字段。
                text = doc.get("content")
                matches = md_img_pattern.findall(text)
                for img_url in matches:
                    img_url = img_url.strip()
                    # 放入 set 可以去掉重复地址；如果同一个 URL 出现多次，只保留一个。
                    seen.add(img_url)
            images = list(seen)

            # 生成文本已经通过 delta 发完；final 表示流结束，并附带要展示的图片。
            put_data(task_id, "final", {"image_urls":images})

        return {
            "message_id": message_id,
            "answer": answer,
            "history": get_recent_message(session_id),
        }





# ============================================================================
# 【总结】
# 1. 这个节点统一处理“直接回复”和“RAG 生成回答”两个终点，前端只关心 final
#    事件是否到达；有 answer 时直接发文本，没有 answer 时先累积多个 delta。
# 2. 模型需要的上下文来自重排后的文档，而不是原始 Milvus 结果。字段已被 node_rerank
#    统一为 title、content、url、source，因此这里按这组字段拼接提示词。
# 3. 流式生成有两个目的：逐段发给前端以改善等待体验；同时在 Python 中累加完整
#    字符串，以便结束后保存历史。
# 4. 直接回复分支不再保存数据库，是因为 NodeItemNameConfirm 已经在生成 answer 时
#    调用过 save_chat_message。读两个节点时要连起来看，避免误以为历史缺失。
# 5. history 仍按 MongoDB 返回的最新在前顺序拼接；prompt 超过 12000 字符时会直接
#    截断尾部。image_urls 来自候选 content 中的 Markdown 图片，并用 set 去重。
# ============================================================================
