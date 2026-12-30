# 我们主要就是写配置类，以后只要有配置就有对应的配置类
import os

from dotenv import load_dotenv
# load_dotenv(override=True)
#不加override=True还是会先从环境变量当中去找，写上这个参数意思就是不要找环境变量，全部从.env当中找


#如果我们使用上面的写法，那么也要找.env文件，只是是相对自己去查找，自己目录当中没有就往上找
#也就是我们说的爬楼效应，但是这样找文件效率低，如果在其它目录出现同名文件，那么以第一次找到为准
#找到就不再往上找了，此时配置文件可能没找对。拿到的配置就是错的

#所以推荐下面写法
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.env"))
load_dotenv(dotenv_path=env_path, override=True)


class MineruConfig:
    mineru_token = os.getenv("MINERU_TOKEN")

#配置文件当中拿到的数据默认都是字符串，如果要变为python的其它类型，需要强转
class LLMConfig:
    # ===== 文本大模型：本地 vLLM（Qwen3-8B），地址/key 在 .env 里改成 6006 端口 =====
    # API 密钥（兼容 OpenAI 格式）
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_api_base = os.getenv("OPENAI_API_BASE")
    llm_default_model = os.getenv("LLM_DEFAULT_MODEL")
    llm_default_temperature = float(os.getenv("LLM_DEFAULT_TEMPERATURE"))
    item_model = os.getenv("ITEM_MODEL")

    # ===== 视觉大模型：继续走百炼 qwen-vl，单独一套地址/key =====
    # 文字模型改成本地 vLLM 后，视觉模型不能跟着变，所以用独立配置
    vl_model = os.getenv("VL_MODEL")
    vl_api_base = os.getenv("VL_API_BASE") or openai_api_base
    vl_api_key = os.getenv("VL_API_KEY") or openai_api_key


class MinioConfig:
    minio_endpoint = os.getenv("MINIO_ENDPOINT")
    # 给前端浏览器拼图片 URL 用的公网地址（容器内访问用 minio:9000，浏览器访问用公网 IP）
    minio_public_endpoint = os.getenv("MINIO_PUBLIC_ENDPOINT") or minio_endpoint
    minio_access_key = os.getenv("MINIO_ACCESS_KEY")
    minio_secret_key = os.getenv("MINIO_SECRET_KEY")
    minio_bucket_name = os.getenv("MINIO_BUCKET_NAME")
    minio_img_dir = os.getenv("MINIO_IMG_DIR")


class BGEM3Config:
    bge_m3_path = os.getenv("BGE_M3_PATH")
    bge_m3 = os.getenv("BGE_M3")
    bge_device = os.getenv("BGE_DEVICE")
    bge_fp16 = os.getenv("BGE_FP16") in ("True","true","1","on")


# ===== Embedding 服务：本地 bge-m3 HTTP 服务（6008 /embed）=====
class EmbeddingServiceConfig:
    embed_api_url = os.getenv("EMBED_API_URL")
    embed_api_key = os.getenv("EMBED_API_KEY")


# ===== Rerank 服务：本地 bge-reranker-v2-m3 HTTP 服务（6008 /v1/rerank）=====
class RerankServiceConfig:
    rerank_api_url = os.getenv("RERANK_SERVICE_URL")
    rerank_api_key = os.getenv("RERANK_SERVICE_API_KEY")


# ===== 应用运行配置 =====
class AppConfig:
    # 上传文件暂存根目录（容器内路径，映射到宿主机目录）
    upload_root = os.getenv("UPLOAD_ROOT", "/app/uploads")


class MilvusConfig:
    milvus_url = os.getenv("MILVUS_URL")
    chunks_collection = os.getenv("CHUNKS_COLLECTION")
    item_name_collection = os.getenv("ITEM_NAME_COLLECTION")

class MongoConfig:
    mongo_url = os.getenv("MONGO_URL")
    mongo_db_name = os.getenv("MONGO_DB_NAME")


class MCPConfig:
    mcp_base_url = os.getenv("MCP_BASE_URL")
    mcp_api_key = os.getenv("MCP_API_KEY")


# 保留旧类以兼容历史引用（本地百炼 rerank 配置，部署后不再使用）
class RerankConfig:
    rerank_work_space = os.getenv("RERANK_WORK_SPACE")
    rerank_api_key = os.getenv("RERANK_API_KEY")


if __name__ == '__main__':
    print(os.path.dirname(__file__))
    print(os.path.join(os.path.dirname(__file__), "../../.env"))
    print(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.env")))