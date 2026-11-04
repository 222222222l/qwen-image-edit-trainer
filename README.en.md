# Qwen Image Edit Trainer

[中文](README.md) · [English](README.en.md)

A Diffusers-based LoRA training integration for Qwen image editing, with single-reference `QwenImageEdit`, multi-reference `QwenImageEditPlus`, caching, resume, and optional validation paths. Source lives in [`qwen-image-edit-trainer/`](qwen-image-edit-trainer/). This is an independently maintained integration, not the official Qwen training implementation.

## Getting started

```bash
git clone https://github.com/222222222l/qwen-image-edit-trainer.git
cd qwen-image-edit-trainer/qwen-image-edit-trainer
```

See the [Chinese guide](qwen-image-edit-trainer/README.md) / [English guide](qwen-image-edit-trainer/README.en.md) for installation, data layout, and launch commands. Package metadata requires Python ≥3.12. Install device-compatible PyTorch/CUDA and configure your own model, data, and cache paths.

## Current boundary

The repository does not provide a complete quality benchmark under a fixed hardware/data protocol. Multi-GPU or cache support does not establish training efficiency or generalization. Reproduction requires pinned Diffusers, Transformers, PEFT, model revisions, and data splits; a floating latest dependency is not a validated environment.

The former upstream reference `yourusername/qwen-image-finetune` was a placeholder and is not provenance evidence. That invalid reference has been removed. The source chain, third-party notices, and project-level license remain to be established by the maintainer. This documentation update grants no new open-source or commercial rights.
