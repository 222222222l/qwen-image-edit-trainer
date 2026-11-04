# Qwen Image Edit Trainer · 训练说明

[中文](README.md) · [English](README.en.md)

此目录包含 `qflux` 包、两份最小配置及 Accelerate 启动脚本，支持单/多控制图 LoRA 训练。基于源码入口整理的使用说明不等于重新完成真实模型训练。

## 环境

Python ≥3.12。在本目录创建虚拟环境，先安装匹配 CUDA 的 `torch` 与 `torchvision`，再执行：

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

依赖包含 Diffusers ≥0.36.0、Transformers 4.52.4、Accelerate 与 PEFT；这是声明依赖，不是所有组合均已测试。`scripts/train.sh` 默认 BF16 和 SDPA；FlashAttention 为可选路径，须单独核对兼容性。

## 数据与配置

单控制图可使用 `training_images/`、`control_images/`、`captions/` 或支持的 CSV。多控制图使用同名配对：目标图和文本位于 `output/`，参考图位于 `input1/`、`input2/` 等。

编辑 `configs/qwen_image_edit_minimal.yaml` 或 `configs/qwen_image_edit_plus_minimal.yaml`，设置 `model.pretrained_model_name_or_path`、`data.init_args.dataset_path`、`logging.output_dir` 与 `cache.cache_dir`。多参考任务还需设置 `selected_control_indexes`。数据划分必须隔离原图、近重复与同一内容家族，避免配对泄漏。

## 启动

以下命令均在本目录运行：

```bash
# 单卡
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
# 三卡
GPU_IDS=0,1,2 NUM_PROCESSES=3 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
# 只预缓存
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --cache
# 已有匹配缓存
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --fit-no-cache
# 恢复指定训练状态
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --resume /path/to/checkpoint-last
```

先确认少量样本的读取、条件对应、有限损失、参数梯度和保存/恢复，再扩大训练。`validation.enabled: false` 只适合最初的执行检查，不能替代固定留出集验证。

## 证据与许可

记录代码和依赖修订、权重哈希、样本清单、global/micro batch、累积步数、峰值显存与每步时间。比较原生底模、正确参考、错误参考以及 LoRA 关闭条件，分别检查编辑完成度和非目标区域保持。仓库未建立统一质量基准或硬件最低需求。

上游来源与许可证尚未完整记录，见[仓库总览](../README.md)。基础模型、数据和依赖各自适用原有条款。
