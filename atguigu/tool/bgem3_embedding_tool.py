# Embedding 工具：调用本地 bge-m3 HTTP 服务（第二步的 6008 /embed）
# 返回结构保持与原来一致：{"dense": [[...], ...], "sparse": [{下标:权重}, ...]}
import json
import urllib.request

from atguigu.config.config import EmbeddingServiceConfig
from atguigu.tool.json_format import json_format


def get_bgem3_embedding(text_list):
    """把一批文本转成稠密 + 稀疏向量。

    :param text_list: List[str]
    :return: {"dense": List[List[float]], "sparse": List[Dict[int, float]]}
    """
    payload = json.dumps({"texts": list(text_list)}).encode("utf-8")
    req = urllib.request.Request(
        EmbeddingServiceConfig.embed_api_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": EmbeddingServiceConfig.embed_api_key or "",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read().decode("utf-8")

    result = json.loads(body)
    # JSON 会把稀疏字典的整数下标变成字符串，这里转回 int，
    # 保持与本地 BGEM3EmbeddingFunction 输出一致（Milvus 稀疏向量要求 int 下标）
    sparse = [
        {int(k): v for k, v in item.items()}
        for item in result.get("sparse")
    ]
    return {
        "dense": result.get("dense"),
        "sparse": sparse,
    }


if __name__ == '__main__':
    res = get_bgem3_embedding(["我爱杨幂", "我爱赵丽颖"])
    print(json_format(res))