"""环境自检脚本：检查 PyTorch 是否可以使用 NVIDIA GPU（CUDA）。

运行方式：
    python atguigu/tool/check_cuda_tool.py

它会打印：
    - CUDA 是否可用；
    - 显卡数量、名称、计算能力；
    - 每块显卡的总显存、已分配显存、已预留显存；
    - CUDA 和 cuDNN 的版本。

【Python 小贴士】
- 本文件没有函数和类，属于“脚本”。Python 执行文件时会从上到下执行所有语句，
  所以 import 它也会立刻运行并打印结果，不要在业务代码里导入这个文件。
- Mac 没有 CUDA，torch.cuda.is_available() 会返回 False；
  Apple 芯片使用 MPS 加速（见 .env 中的 BGE_DEVICE=mps），不使用 CUDA。
"""

import torch

print('=== GPU 信息检测 ===')
# f-string 里可以把表达式写在花括号中，例如 {torch.cuda.is_available()}。
print(f'GPU 可用：{torch.cuda.is_available()}')

if torch.cuda.is_available():
    # 获取显卡数量，然后用 range() 逐张查看。
    gpu_count = torch.cuda.device_count()
    print(f'显卡数量：{gpu_count}')

    # 遍历每块显卡的详细信息。
    for i in range(gpu_count):
        print(f'\n--- 显卡 {i} ---')
        print(f'名称：{torch.cuda.get_device_name(i)}')
        print(f'计算能力：{torch.cuda.get_device_capability(i)}')

        # 显存原始单位是字节，除以 1024 的 3 次方换算成 GB。
        # :.2f 表示保留两位小数。
        total_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        print(f'总显存：{total_memory:.2f} GB')

        # 查看当前显存使用情况：
        # memory_allocated 是 PyTorch 已实际分配出去的显存，
        # memory_reserved 是 PyTorch 向系统申请并保留、供后续复用的显存。
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        print(f'已分配显存：{allocated:.2f} GB')
        print(f'已预留显存：{reserved:.2f} GB')

        # 查看 CUDA 和 cuDNN 版本。
        print(f'CUDA 版本：{torch.version.cuda}')
        print(f'cuDNN 版本：{torch.backends.cudnn.version()}')
else:
    print('未检测到可用的 GPU，将使用 CPU')


# ============================================================================
# 【总结】
# 1. 一次性环境检查脚本，直接 `python atguigu/tool/check_cuda_tool.py` 运行。
# 2. 打印内容：CUDA 是否可用、显卡数量/名称/计算能力、显存情况、CUDA/cuDNN 版本。
# 3. 判断依据是 torch.cuda.is_available()：
#       - Linux + NVIDIA 显卡：通常为 True，可以使用 CUDA 加速；
#       - Mac：不支持 CUDA，会提示使用 CPU；本项目在 Mac 上使用 MPS。
# 4. 本脚本只用于检查环境，不参与项目的业务流程。
# ============================================================================
