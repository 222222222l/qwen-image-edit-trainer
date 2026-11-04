# Qwen Image Edit Trainer

[中文](README.md) · [English](README.en.md)

基于 Diffusers 管线的 Qwen 图像编辑 LoRA 训练工具，包含单参考 `QwenImageEdit`、多参考 `QwenImageEditPlus`、数据缓存、恢复训练与可选验证入口。源码位于 [`qwen-image-edit-trainer/`](qwen-image-edit-trainer/)。这是独立维护的训练集成，不代表 Qwen 官方训练实现。

## 开始使用

```bash
git clone https://github.com/222222222l/qwen-image-edit-trainer.git
cd qwen-image-edit-trainer/qwen-image-edit-trainer
```

后续安装、数据布局和启动方式见 [中文说明](qwen-image-edit-trainer/README.md) / [English guide](qwen-image-edit-trainer/README.en.md)。包元数据要求 Python ≥3.12。必须安装与设备匹配的 PyTorch/CUDA，并设置自己的权重、数据与缓存路径。

## 当前边界

仓库未提供统一硬件/数据条件下的完整效果基准，不能从支持多卡或缓存推断训练效率或泛化效果。精确复现需要固定 Diffusers、Transformers、PEFT、模型修订和数据划分；不要直接把浮动的最新依赖当作已验证环境。

原说明含占位上游地址 `yourusername/qwen-image-finetune`，不能作为来源证据。本次移除此无效引用；代码来源链、第三方版权声明与项目级许可仍待维护者补齐。文档整理不新增开源或商用授权。
