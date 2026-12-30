"""使用 RRF 融合普通召回和 HyDE 召回的两份候选列表。

RRF 是 Reciprocal Rank Fusion（倒数排名融合）的缩写。不同检索方式给出的原始
分数可能不在同一个尺度上：一路的高分和另一路的高分无法直接比较。因此 RRF
只关注“在某一路中排第几”，公式为：

    score(d) = Σ weight / (k + rank_i(d))

其中：
- ``rank_i(d)`` 是文档 d 在第 i 路中的名次，本代码从 1 开始；
- ``weight`` 是这一路的权重，本节点给两路都设成 1；
- ``k`` 是平滑常数，本节点固定为 60。

如果同一个 chunk 在两路都出现，它的两份 RRF 分数会相加。名次越靠前，单项得分
越高；被多路同时召回的 chunk 也会得到更多分数。

【当前融合范围】
本节点只读取 ``embedding_chunks`` 和 ``hyde_embedding_chunks``，不读取
``web_search_docs``。网络结果没有 Milvus 的数值 id，字段结构也不完全相同，
它会在下游的 node_rerank 中与这里的 10 条本地结果一起重排。

【处理流程】
1. 把普通召回、HyDE 召回组成两份“列表 + 权重”的二元组；
2. 对每份列表从名次 1 开始遍历，计算 ``weight / (60 + rank)``；
3. 用 chunk 的 ``id`` 作为字典键去重；再次遇到相同 id 就把分数相加；
4. 把去重后的结果按分数从高到低排序，取前 10 条返回。

【Python 学习点】
- ``for chunks, weight in weighted_chunks``：把二元组解包成两个变量。
- ``enumerate(chunks, start=1)``：同时得到名次和 chunk，名次从 1 而不是 0 开始。
- ``rrf_dict[id] = chunk``：字典保存对象引用。首次出现时还会修改原 chunk 的
  ``score``，所以本节点会覆盖两路召回原来的向量分数。
- ``sorted(..., key=lambda x: x["score"], reverse=True)`` 返回新列表；reverse=True
  表示降序。``lambda`` 用来告诉 sorted 每条结果按哪个值比较。
- ``[:10]`` 是列表切片，只保留排序后的前 10 条。
"""

from atguigu.query_process.base import NodeBase
from atguigu.query_process.state import QueryGraphState
from atguigu.tool.json_format import json_format
from atguigu.tool.logger import logger

class NodeRrf(NodeBase):
    """按名次融合普通召回与 HyDE 召回，并返回得分最高的 10 条本地结果。"""

    # 覆盖父类默认 name，供 LangGraph 注册和连接节点。
    name: str = "node_rrf"

    def process(self, state: QueryGraphState):
        """
        计算两路候选的 RRF 分数、按 id 合并，并按分数取出前 10 条。

        当前代码假设两路字段都存在且是列表；如果缺失或为 None，enumerate 会
        抛出 TypeError，本节点没有为这种情况设计默认空列表。
        """
        embedding_chunks = state.get("embedding_chunks")
        hyde_embedding_chunks = state.get("hyde_embedding_chunks")

        # 每一对都是 (候选列表, 这一路的权重)。两个列表权重相同，因此它们对
        # 最终分数的影响相同；若以后要强调某一路，可以修改对应权重。
        weighted_chunks = [
            (embedding_chunks,1),
            (hyde_embedding_chunks,1),
        ]

        # 用字典按 chunk 的 Milvus id 去重：
        # 键是 id，值是对应的 chunk 字典。
        rrf_dict = {}
        for chunks,weight in weighted_chunks:
            # idx 表示当前 chunk 在本路列表中的名次，从 1 开始。
            for idx, chunk in enumerate(chunks,start=1):
                id = chunk.get("id")
                # 名次越靠前，分母越小，计算出的单路分数越高。
                score = weight / (60 + idx)
                if id in rrf_dict:
                    # 同一 chunk 被两路同时召回：在首次保存的字典中累加分数。
                    rrf_dict[id]["score"] = rrf_dict[id].get("score") + score
                else:
                    # 首次见到该 id 时，把原来的向量分数覆盖为 RRF 分数。
                    # 注意，chunk 是上游列表中的原字典对象，所以原列表也会被修改。
                    chunk["score"] = score
                    rrf_dict[id] = chunk

        # dict.values() 是字典中的全部 chunk 视图。sorted 会将其排成一个新列表，
        # key 函数从每个字典取 score，reverse=True 表示从大到小。
        # 排序后切片 [:10]，只留下前 10 条。
        rrf_chunks = sorted(rrf_dict.values(), key=lambda x: x["score"],reverse=True)[:10]

        return {
            "rrf_chunks": rrf_chunks,
        }



if __name__ == '__main__':
    # 下面模拟上一阶段两路召回的返回值，让本节点不连接 Milvus 也能演示融合。
    # 样例里普通召回和 HyDE 召回都包含相同 id 的 chunk。
    node = NodeRrf()
    init_state = {
        "embedding_chunks": [
        {
            "title": "无标题",
            "file_title": "万用表RS-12的使用",
            "content": "无标题\n\n![图片为RS PRO品牌数字万用表（型号RS-12）的使用说明书封面，含品牌标识、型号、编号及CE认证标志。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/a6c9fcfb41cfc997c0f88e35c06f34818e7b53d83d92fa3580257172c1c24ec7.jpg)\n\n使用说明书\n\nRS-12\n\n编号: 123-1939\n\n数字万用表",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650337,
            "score": 0.7961134314537048,
            "source": "local"
        },
        {
            "title": "无标题",
            "file_title": "万用表RS-12的使用",
            "content": "无标题\n\n使用说明书\n\nRS-12\n\n编号: 123-1939\n\n数字万用表\n\n![图片为RS-12数字万用表的使用说明书封面及安全手册部分，含型号、编号、CE标志及安全警告，提示勿超量程使用。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/16f1ae918c8905b9e4fc1d0c08fe8a9b55c34d69f4c1191f790bf08571419299.jpg)\n\nCE",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650338,
            "score": 0.7951930165290833,
            "source": "local"
        },
        {
            "title": "## 控制与端口",
            "file_title": "万用表RS-12的使用",
            "content": "## 控制与端口\n\n1.LCD液晶显示\n\n2.功能选择转盘\n\n3.10A端口\n\n4.COM端口\n\n5.正极端口\n\n6.数据保持按键\n\n7.背光按键\n\n![该图为数字万用表结构图，标注了LCD显示、功能转盘、测试端口（10A、COM、正极）、数据保持与背光键，并说明了功能符号含义及安全警示。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/d6946861c4592804bd8d7e75b58029565712d4dc58f855e374bf0fcf370c91dd.jpg)\n",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650345,
            "score": 0.7933050990104675,
            "source": "local"
        },
        {
            "title": "无标题",
            "file_title": "万用表RS-12的使用",
            "content": "无标题\n\nCE\n\n![图片展示了一款RS-12型数字万用表的外观及部分使用说明书，含量程旋钮、显示屏（显示“HOLD -18.88”）和安全注意事项。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/17a896b47789994e2944e1590940a56fff9a93c68fed9b924cd572f4917cf087.jpg)",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650339,
            "score": 0.7902743816375732,
            "source": "local"
        },
        {
            "title": "## 安全标识",
            "file_title": "万用表RS-12的使用",
            "content": "## 安全标识\n\nCAUTION 表明此处可能出现危险电压，请避开以免导致仪表的损坏。\n\n![图片为电气安全标识，提示操作需参照说明书，警告存在危险电压，禁止连接500VAC/VDC电路，以防人身伤害或设备损坏。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/87ccf38edca64aa36a803d7091a6385340dace221ee3105f93037e3b4285d161.jpg)\n\n请勿连接到500VAC或VDC的电路上。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650342,
            "score": 0.7819786667823792,
            "source": "local"
        },
        {
            "title": "## 安全标识",
            "file_title": "万用表RS-12的使用",
            "content": "## 安全标识\n\n![图片为三角形感叹号安全警示标识，提示操作需参照说明书，注意高压危险，避免人身伤害或设备损坏。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/2ec4f0e7e8b05c73503dc25db1ad0e65b99a06b2dea8d8a9525a1865c75095e0.jpg)\n\n表明此操作须参照说明书进行。\n\nWARNING 表明此处可能出现危险电压，请避开以免导致死亡或严重伤害。\n\nCAUTION 表明此处可能出现危险电压，请避开以免导致仪表的损坏。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650341,
            "score": 0.7762690186500549,
            "source": "local"
        },
        {
            "title": "## 操作指导",
            "file_title": "万用表RS-12的使用",
            "content": "## 操作指导\n",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650352,
            "score": 0.6575058698654175,
            "source": "local"
        },
        {
            "title": "## 电阻测量",
            "file_title": "万用表RS-12的使用",
            "content": "## 电阻测量\n\n![图片展示数字万用表测量电阻的操作步骤及短路蜂鸣、二极管测试方法，强调断电安全与正确接线。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/3dce15efe5689c2d8c904dfbbb653eef71ce00b270bd08d47e3b474af2fb68a8.jpg)",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650364,
            "score": 0.604721188545227,
            "source": "local"
        },
        {
            "title": "## 电池安装",
            "file_title": "万用表RS-12的使用",
            "content": "## 电池安装\n\n警告: 为防触电, 打开电池后盖前后，请勿操作仪表并把表笔与电源断开。\n\n1. 把表笔与仪表断开。\n\n2. 用螺丝刀拧开电池后盖上的螺母。\n\n3. 正确安装电池，正负极应一致。\n\n4. 盖上电池后盖并拧紧螺丝钉。\n\n警告: 为防触电,在电池后盖安装和固定之前，请勿操作仪表。\n\n注意: 若仪表出现工作不正常，请检测保险丝和电池是否完好以及是否放在正确的位置。\n",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650351,
            "score": 0.6040850877761841,
            "source": "local"
        },
        {
            "title": "## 交流电压测量",
            "file_title": "万用表RS-12的使用",
            "content": "## 交流电压测量\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n![图片展示数字万用表测量电压的接线图（红表笔接正极、黑表笔接负极），并附有直流/交流电压及直流电流测量的操作步骤与注意事项。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/84c37b209829d15820d5bbe76bbc98e1bf9eddc58bd9c983fc710cb2747d341b.jpg)\n\n1. 将功能转盘置于V AC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650358,
            "score": 0.5995519161224365,
            "source": "local"
        }
    ],
        "hyde_embedding_chunks": [
        {
            "content": "## 交流电压测量\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n![图片展示数字万用表测量电压的接线图（红表笔接正极、黑表笔接负极），并附有直流/交流电压及直流电流测量的操作步骤与注意事项。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/84c37b209829d15820d5bbe76bbc98e1bf9eddc58bd9c983fc710cb2747d341b.jpg)\n\n1. 将功能转盘置于V AC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650358,
            "title": "## 交流电压测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.8332809209823608,
            "source": "local"
        },
        {
            "content": "## 直流电流测量\n\n注意：在10A情况下测量时间不能超过30秒，否则将可能损坏仪表或表笔。\n\n![图片展示数字万用表测量电压的接线方式：黑表笔接COM，红表笔接V端口，表笔并联被测电路，显示屏读取交流/直流电压值。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/eb330b9b1b79716fc9feacd30808b4ed86c395ebaab24c29dec65d68060e10be.jpg)\n\n1. 将黑色表笔插入负极COM端口。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650360,
            "title": "## 直流电流测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.8275366425514221,
            "source": "local"
        },
        {
            "content": "## 直流电流测量\n\n![图片展示数字万用表测量电压的接线图：红黑表笔分别接负载两端，表盘显示1.97V，电路中串联电压表符号“V”和“Load”负载。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/820246ff8d6f448489eb36a1297e028a8ca8ff17100aecb8aa38d685b069fc19.jpg)",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650362,
            "title": "## 直流电流测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.8210547566413879,
            "source": "local"
        },
        {
            "content": "## 电阻测量\n\n![图片展示数字万用表测量电阻的操作步骤及短路蜂鸣、二极管测试方法，强调断电安全与正确接线。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/3dce15efe5689c2d8c904dfbbb653eef71ce00b270bd08d47e3b474af2fb68a8.jpg)",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650364,
            "title": "## 电阻测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.8181809186935425,
            "source": "local"
        },
        {
            "content": "## 电阻测量\n\n警告: 为防触电,测量前应断开电源，把所有电容放电，取出电池和拔掉电线。\n\n1. 将功能转盘置于最高电阻Ω位置\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极Ω端口\n\n3. 把表笔接触被测电路或元件。测试时最好断开电路的一端，以使剩余的电路不会干扰被测电阻数值。\n\n4. 读取显示屏上读数，然后将功能转盘调至最低电阻Ω档位，通常大于实际电阻或预测电阻.读数由精确的小数点和数值表示。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650363,
            "title": "## 电阻测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.8165602087974548,
            "source": "local"
        },
        {
            "content": "## 直流电压测量\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n1. 将功能转盘置于V DC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。\n\n3. 将表笔尖端接触被测物,确保极性正确(红色连正极,黑色连负极)。\n\n4. 显示屏上读取电压值。显示屏显示了精确的小数点，数值。若极性颠倒，数值前将显示负号。\n",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650356,
            "title": "## 直流电压测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.5604835152626038,
            "source": "local"
        },
        {
            "content": "## 交流电压测量\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。\n\n3. 将表笔尖端接触被测物。\n\n4. 显示屏上读取电压值。显示屏显示了精确的小数点，数值和(AC,V等)符号。\n\n在显示屏上读取电压数据。不断重调功能转盘至低交流电压档位获得高分辨率读数。读数由精确的小数点和数值表示。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650359,
            "title": "## 交流电压测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.5558934807777405,
            "source": "local"
        },
        {
            "content": "## 直流电流测量\n\n1. 将黑色表笔插入负极COM端口。\n\n2. 测量直流200mA 以下的电流,将功能转盘置于最高DC mA档位，并将红色表笔插入mA端口。\n\n3. 测量直流10A时,将功能转盘置于10A档位，并将红色表笔(10A)端口。\n\n4. 断开被测电路的电源。在你想测量电流的位置打开电路绝缘层。\n\n5. 将黑色表笔接触被测电路的负极，红色表笔接触被测电路正极。\n\n6. 接通电源。\n\n7. 在显示屏上读取读数。进行mA DC测量时,不断重调功能转盘至低mA DC档位获得高分辨率读数.读数由精确的小数点和数值表示。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650361,
            "title": "## 直流电流测量",
            "file_title": "万用表RS-12的使用",
            "score": 0.5510099530220032,
            "source": "local"
        },
        {
            "content": "## 安全标识\n\nCAUTION 表明此处可能出现危险电压，请避开以免导致仪表的损坏。\n\n![图片为电气安全标识，提示操作需参照说明书，警告存在危险电压，禁止连接500VAC/VDC电路，以防人身伤害或设备损坏。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/87ccf38edca64aa36a803d7091a6385340dace221ee3105f93037e3b4285d161.jpg)\n\n请勿连接到500VAC或VDC的电路上。",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650342,
            "title": "## 安全标识",
            "file_title": "万用表RS-12的使用",
            "score": 0.5500806570053101,
            "source": "local"
        },
        {
            "content": "## 控制与端口\n\n1.LCD液晶显示\n\n2.功能选择转盘\n\n3.10A端口\n\n4.COM端口\n\n5.正极端口\n\n6.数据保持按键\n\n7.背光按键\n\n![该图为数字万用表结构图，标注了LCD显示、功能转盘、测试端口（10A、COM、正极）、数据保持与背光键，并说明了功能符号含义及安全警示。](http://10.211.55.100:9000/knowledge-base/upload-images/20261220/万用表RS-12的使用/d6946861c4592804bd8d7e75b58029565712d4dc58f855e374bf0fcf370c91dd.jpg)\n",
            "item_name": "RSPRORS-12数字万用表",
            "id": 471209229757650345,
            "title": "## 控制与端口",
            "file_title": "万用表RS-12的使用",
            "score": 0.5481723546981812,
            "source": "local"
        }
    ]
    }

    result = node(init_state)
    logger.info(json_format(result))



# ============================================================================
# 【总结】
# 1. RRF 使用的是“名次”，不是 Milvus 原始 distance。这样即使两路分数范围和
#    尺度不同，也可以用同一个公式公平融合。
# 2. 同一 id 在两路中都出现时会累加分数：说明它既被普通问题召回，也被 HyDE
#    假设答案召回，因此获得更高的综合排名。
# 3. 当前只融合两路本地结果，权重都为 1，k 固定为 60，最终最多保留 10 条。
# 4. 本节点会就地修改首次出现的原 chunk，把 score 从向量分数覆盖为 RRF 分数。
#    如果需要保留原始分数，这种方式就不合适，应在副本上计算。
# 5. 去重依赖 id。上游 Milvus 结果通常都带 id；若某条数据缺少 id，多条记录都会
#    使用 None 作为键，从而被错误地当成同一个 chunk。
# ============================================================================
