"""模型下载脚本：从 ModelScope 下载 BGE-M3 模型到本地。

BGE-M3 是本地运行的向量模型，负责把文字编码成向量。
首次使用前运行一次本脚本：
    python atguigu/tool/download_bgem3.py

下载完成后，把得到的目标目录配置到 .env 的 BGE_M3_PATH 中，
以后加载模型时就会直接读取本地文件，不需要再次联网。

【Python 小贴士】
- 这是“脚本”而不是“模块”：没有函数和类，导入时就会执行下载。
- 所以不要在业务代码里 import 它。
- cache_dir 目前写成了本机的绝对路径，换电脑或换项目目录时需要同步修改。
"""

# 下面这行是早期尝试过的另一种模型仓库写法，保留作对照：
# model_dir = snapshot_download('Xorbits/bge-m3', cache_dir='/Users/sunday/Documents/atguigu/test/kb_RAG/ai_models')
# print(f"模型已下载到: {model_dir}")

from modelscope.hub.snapshot_download import snapshot_download

# snapshot_download 会把模型仓库中的文件下载到 cache_dir 指定的目录。
# 当前 cache_dir 是本机绝对路径，实际模型会落在 .../kb_RAG/ai_models/ 下。
# 其中 'BAAI/bge-m3' 是 ModelScope 上的模型仓库名。
model_dir = snapshot_download('BAAI/bge-m3', cache_dir='/Users/sunday/Documents/atguigu/test/kb_RAG/ai_models')
print(f"模型已下载到: {model_dir}")


# ============================================================================
# 【总结】
# 1. 一次性脚本：从 ModelScope 下载 BAAI/bge-m3 到本地 ai_models/。
# 2. 下载后，把返回的 model_dir 填到 .env 的 BGE_M3_PATH，
#    供 bgem3_embedding_tool.py 加载模型。
# 3. 注意事项：
#       - 注释掉的 Xorbits/bge-m3 是早期尝试，现在使用的是 BAAI/bge-m3；
#       - cache_dir 是硬编码的绝对路径，换机器或换目录时要修改；
#       - 本文件 import 即执行，不要被业务代码导入。
# ============================================================================
