# Rerank 工具：调用本地 bge-reranker-v2-m3 HTTP 服务（第二步的 6008 /v1/rerank）
# 下游节点读取的字段是 index / score，这里把服务返回的 relevance_score 映射成 score
import json
import urllib.request

from atguigu.config.config import RerankServiceConfig


def text_rerank(query, documents):
    """对 documents 按与 query 的相关性重排。

    :return: [{"index": 原下标, "score": 相关性分数}, ...]（已按分数降序）
    """
    payload = json.dumps(
        {
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        RerankServiceConfig.rerank_api_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": RerankServiceConfig.rerank_api_key or "",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read().decode("utf-8")

    result = json.loads(body)
    return [
        {
            "index": item.get("index"),
            "score": item.get("relevance_score", item.get("score", 0.0)),
        }
        for item in result.get("results", [])
    ]


if __name__ == '__main__':
    result = text_rerank(query="我爱谁", documents=["我爱杨幂", "我爱赵丽颖"])
    print(result)