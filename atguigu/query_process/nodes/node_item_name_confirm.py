"""理解当前问题，确认对应商品，并决定是否需要继续检索。

这是查询流程的第一个节点。用户可能只说“它怎么用”或“RS-12”，单看这一句无法
知道具体指哪份资料。本节点会结合最近对话，让 LLM 找出主体名称，把问题改写成
可以独立理解的句子，再去 Milvus 的主体名称集合中查找相似的已入库商品名。

【完整处理流程】
1. 校验 ``session_id`` 和 ``original_query``；
2. 读取该会话最近 10 条历史消息，并把用户当前问题写入 MongoDB；
3. 将对话历史和当前问题交给 LLM，取得 ``item_names`` 和 ``rewritten_query``；
4. 对 LLM 提取的每个名称做两路向量检索，在 ``kb_item_names`` 中找相似主体；
5. 根据检索分数把结果分成“确认、请用户选择、请重新提问”三档；
6. 如果需要直接回复，就保存一条 assistant 消息；
7. 用最终主体名和改写问题更新最近历史，并返回部分 state。

【三档判断规则】
- 候选中有 score > 0.75：主体已确认，answer 设为空字符串，允许条件路由继续到
  三路召回；
- 没有大于 0.75 的结果，但存在 0.6 < score < 0.75：这些名称作为选项返回给用户，
  answer 非空，条件路由会直接到输出节点；
- 没有符合以上条件的候选，或 LLM 没提取到名称：answer 保持“请重新提问”，
  同样直接输出，不进行知识库检索。

刚好等于 0.75 或 0.60 的分数不属于当前两个区间；阅读条件时要注意这里用的是
严格大于、小于，而不是大于等于。

【answer 与路由的关系】
本节点的 answer 不是完整 RAG 答案，而是“是否要拦下检索、直接回复用户”的文本。
answer 为空表示主体已确认，可以继续搜索；非空表示已经准备好向用户追问，应跳过
搜索并交给输出节点发送。

【历史记录】
``get_recent_message`` 按时间倒序返回，最新消息在前，最多 10 条。函数把用户
当前消息插入数据库后再返回这个新消息的 message_id；如果下一步生成了追问回复，
还会插入 assistant 消息并用它的 id 替换 message_id。最后，最近的若干条消息
都会被写入相同的 ``item_names`` 和 ``rewritten_query``。

【Python 学习点】
- 按分数区间筛选候选项时，代码使用带 if 条件的列表推导式。
- ``", ".join(option_item_names)`` 用逗号和空格把字符串列表连成一段文本。
- ``enumerate(item_names)`` 中的 idx 用来从 BGE-M3 返回的向量列表中取同一位置。
- ``json.loads(res.content)`` 把模型返回的 JSON 文本解析成 Python 字典；当前代码
  假定模型严格返回合法 JSON，没有处理 Markdown 代码块或解析异常。
"""

import json
from typing import Any

from langchain.chat_models import init_chat_model

from atguigu.config.config import LLMConfig, MilvusConfig
from atguigu.config.prompt import ITEM_NAME_EXTRACT_SYSTEM_PROMPT, ITEM_NAME_EXTRACT_TEMPLATE
from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger
from atguigu.tool.milvus_tool import hybrid_search, get_reqs
from atguigu.tool.mongo_tool import save_chat_message, get_recent_message, update_item_names


class NodeItemNameConfirm(NodeBase):
    """结合历史确认主体名称，并生成搜索所需的问题改写和路由信号。"""

    # 覆盖父类默认 name，供 LangGraph 注册和连接节点。
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState):
        """
        依次完成历史读取、实体提取、主体对齐和历史回写，返回部分 state。
        """
        # 先取旧历史，再把当前用户消息保存到数据库。
        history_list, message_id, original_query, session_id = self.get_history_and_query(state)

        # 把历史对话和当前问题一起交给 LLM，提取主体名并补全指代。
        item_names, rewritten_query = self.get_item_names(history_list, original_query)

        # 默认没有确认主体，所以先准备“请重新提问”的直接回复。
        final_item_names = []
        answer = "请重新提问"

        # 只有 LLM 提取到至少一个名称时，才有必要去 Milvus 查找相似主体。
        if item_names:
            # 对每个候选名称做本地向量检索，得到相似名称和分数列表。
            search_item_name_list = self.get_search_item_names(item_names)
            # 根据分数阈值决定是确认、让用户选择，还是重新提问。
            answer, final_item_names = self.align_item_names(answer, final_item_names, search_item_name_list)

        # 根据是否已有直接回复保存 assistant 消息，并把本次结果回写到历史记录。
        message_id = self.handler_history(answer, final_item_names, message_id, rewritten_query, session_id)

        return {
            "message_id": message_id,
            "answer": answer,
            "item_names": final_item_names,
            "rewritten_query": rewritten_query,
            "history": get_recent_message(session_id),  # 因为改过了，要重新拿最新的历史记录，用于更新item_names
        }

    def handler_history(self, answer: str, final_item_names, message_id,rewritten_query, session_id):
        """保存需要直接发送的回复，并把本次识别结果补进最近历史。

        answer 非空时，它就是要直接发给用户的追问或提示，因此额外插入一条
        assistant 消息。函数返回的 message_id 随后会作为本次回复/消息的标识。

        最后读取最近 10 条历史，把同一个 item_names 和 rewritten_query 写到这些
        记录的 _id 上。注意，这会覆盖最近历史中原有的相应字段；如果较早对话谈
        的是另一个主体，它也会被本次结果覆盖。
        """
        if answer:
            # 插入成功后，save_chat_message 返回新 assistant 消息的 MongoDB _id。
            # 变量名 message_id 被重新绑定，后续返回的不再是用户消息 id。
            message_id = save_chat_message(session_id, "assistant", answer) 
        # 刚保存过 assistant 消息时，需要重新查询才能把它也包含进最近的记录。
        history_list = get_recent_message(session_id)
        # 列表推导式只取每条 MongoDB 文档的 _id，组成批量更新所需的列表。
        ids = [item.get("_id") for item in history_list]
        if ids:
            # update_many 会把这里给出的字段写入 ids 对应的全部历史文档。
            update_item_names(ids, item_names=final_item_names, rewritten_query=rewritten_query)
        return message_id

    def align_item_names(self, answer: str, final_item_names, search_item_name_list):
        # print(json_format(search_item_name_list))  # 打印搜索结果，用于调试
        # 把候选项按 score 分到两个列表。列表推导式中的 if 会过滤掉不满足条件的项。
        confirm_item_names = [item.get("search_item_name") for item in search_item_name_list if 
                              item.get("score") > 0.75]
        option_item_names = [item.get("search_item_name") for item in search_item_name_list if 
                             item.get("score") < 0.75 and item.get("score") > 0.6]

        if confirm_item_names:
            # answer 为空是给条件路由的信号：主体已明确，可以进入三路召回。
            final_item_names = confirm_item_names
            answer = ""
        elif option_item_names:
            # 分数不够高，只能给用户几个可能选项，暂停检索并要求澄清。
            final_item_names = []
            answer = f"请确认您问的是哪个商品{", ".join(option_item_names)}"
        else:
            # 没有可用候选时，不把模糊名称传给搜索节点。
            final_item_names = []
            answer = "请重新提问"
        return answer, final_item_names

    def get_search_item_names(self, item_names):
        """在 kb_item_names 集合中查找与 LLM 提取名称相似的已入库主体。

        一次调用会为整个 item_names 列表编码，所以返回的向量按输入顺序排列。
        enumerate 的 idx 用来取出当前名称对应的稠密、稀疏向量；如果顺序错位，
        就会拿 A 名称去比较 B 名称的结果。
        """
        embeddings = get_bgem3_embedding(item_names)
        search_item_name_list = []
        for idx, item_name in enumerate(item_names):
            dense_data = embeddings.get("dense")[idx]
            sparse_data = embeddings.get("sparse")[idx]

            # 默认稠密检索使用 COSINE，稀疏检索使用 IP；expr 为 None，
            # 因此会在整个 kb_item_names 集合里搜索。
            reqs = get_reqs(
                dense_data=[dense_data],
                sparse_data=[sparse_data],
                dense_anns_field="dense_vector",
                sparse_anns_field="sparse_vector",
            )

            # ranker=(0.8, 0.2) 中前后两项分别对应 dense 和 sparse；
            # entity 会带回 file_title 和 item_name 两个字段。
            res = hybrid_search(
                collection_name=MilvusConfig.item_name_collection,
                reqs=reqs,
                output_fields=["file_title", "item_name"],
                ranker=(0.8, 0.2)
            )

            # print(json_format(res))  # 打印混合结果，用于调试
            # hybrid_search 通常返回双层列表：外层对应每次查询，内层是候选列表。
            if res:
                for item in res[0]:
                    # 统一保存分数、库里命中的名称和 LLM 最初提取的名称。
                    # 后续打分只看 search_item_name；origin_item_name 方便追踪来源。
                    search_item_name_list.append({
                        "score": item.get("distance"),
                        "search_item_name": item.get("entity").get("item_name"),
                        "origin_item_name": item_name
                    })
        return search_item_name_list

    def get_item_names(self, history_list, original_query: str):
        """用 LLM 从当前问题和历史中提取主体名，并生成独立的改写问题。

        history_context 是一段普通字符串，每行形如 ``user: 文本`` 或
        ``assistant: 文本``。get_recent_message 返回最新消息在前，因此拼接结果
        也是倒序。当前实现没有先反转或排序，模型实际看到的对话时间顺序如此。
        """
        history_context = ""
        for history in history_list:
            role = history.get("role")
            text = history.get("text")
            history_str = f"{role}:{text}\n"
            history_context += history_str

        # print(history_context)  # 打印历史对话文本，用于调试
        # 用 LLMConfig 中配置的聊天模型完成实体提取和问题改写。
        llm = init_chat_model(
            model=LLMConfig.llm_default_model,
            model_provider="openai",
            base_url=LLMConfig.openai_api_base,
            api_key=LLMConfig.openai_api_key,
            temperature=LLMConfig.llm_default_temperature
        )

        # system prompt 约束输出格式；user prompt 填入历史文本和当前问题。
        messages = [
            {"role": "system", "content": ITEM_NAME_EXTRACT_SYSTEM_PROMPT},
            {"role": "user",
             "content": ITEM_NAME_EXTRACT_TEMPLATE.format(history_text=history_context, original_query=original_query)},
        ]

        res = llm.invoke(input=messages)

        # prompt 要求模型输出纯 JSON，所以这里直接用 json.loads 解析。
        # 如果模型额外加了 ```json 代码块，json.loads 会失败；当前没有清理或兜底。
        res_dict = json.loads(res.content)
        # 第二个参数是找不到键时的默认值，不是在原字典上设置默认值。
        item_names = res_dict.get("item_names", [])
        rewritten_query = res_dict.get("rewritten_query", original_query)
        return item_names, rewritten_query

    def get_history_and_query(self, state: QueryGraphState):
        """校验会话和问题，读取旧历史，再保存当前用户消息。

        返回四项：旧历史列表、新用户消息的 _id、原始问题、会话 id。
        注意先读取历史再保存当前消息，所以这里返回的 history_list 不包含本次问题；
        当前问题会单独作为 original_query 交给 LLM。
        """
        session_id = state.get("session_id")
        original_query = state.get("original_query")

        if not session_id:
            logger.error("session_id不能为空")
            raise ValueError("session_id不能为空")

        if not original_query:
            logger.error("original_query不能为空")
            raise ValueError("original_query不能为空")

        # 最近 10 条按时间倒序返回，最新消息在前。
        history_list = get_recent_message(session_id)

        # 这里是插入操作，因此返回值是新生成的消息 _id。
        message_id = save_chat_message(session_id, "user", original_query)
        return history_list, message_id, original_query, session_id


if __name__ == '__main__':

    # 单文件调试会向 test_001 会话写入几条真实消息，然后模拟一句依赖上下文的问题。
    session_id = "test_001"
    save_chat_message(session_id,"user","咨询下烫金机")
    save_chat_message(session_id,"assistant","您好，请问是哪个型号")
    save_chat_message(session_id,"user","rs-12")
    save_chat_message(session_id,"assistant","具体有什么问题呢？")

    # 初始化图状态
    init_state = {
        "session_id": "test_001",
        "original_query": "咋用",
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)
    # 将返回的图状态进行json序列化
    logger.info(json_format(result))



# ============================================================================
# 【总结】
# 1. 本节点解决“用户说的是哪一个主体”的问题。LLM 负责结合上下文提取和改写，
#    Milvus 负责把提取出的名称与已入库主体做相似度比较。
# 2. answer 同时承担“直接回复文本”和“路由信号”两个职责：为空才继续三路召回，
#    非空则由条件路由直接进入输出节点。
# 3. 主体检索使用 (0.8, 0.2) 的稠密/稀疏融合权重。分数分档写在 align_item_names
#    中：大于 0.75 确认，0.6 到 0.75 之间给选项，其余要求重新提问。
# 4. message_id 的指向会变化：确定主体时保存用户消息并返回其 id；需要直接回复时
#    还会插入 assistant 消息，并改用 assistant 消息的 id 返回。
# 5. 最近历史会整体回填当前 item_names 和 rewritten_query，且拼接给 LLM 时仍是
#    最新在前的倒序。这是当前实现的实际行为；如果后续对话涉及多个主体，需要
#    留意这种回填可能让较早记录也带上本次主体名。
# ============================================================================
