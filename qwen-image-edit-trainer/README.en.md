# Qwen Image Edit Trainer · Training guide

[中文](README.md) · [English](README.en.md)

This directory contains `qflux`, two minimal configurations, and an Accelerate launcher for single-/multi-control-image LoRA training. This source-based guide is not a claim that full real-model training was rerun.

## Environment

Use Python ≥3.12. Create a virtual environment here, install CUDA-compatible `torch` and `torchvision`, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Declared dependencies include Diffusers ≥0.36.0, Transformers 4.52.4, Accelerate, and PEFT; this does not validate every version combination. `scripts/train.sh` defaults to BF16 and SDPA. FlashAttention is optional and requires separate compatibility checks.

## Data and configuration

Single-control data can use `training_images/`, `control_images/`, and `captions/`, or a supported CSV. For multiple controls, pair files by basename: target images and captions in `output/`, references in `input1/`, `input2/`, and so on.

Edit `configs/qwen_image_edit_minimal.yaml` or `configs/qwen_image_edit_plus_minimal.yaml`: set `model.pretrained_model_name_or_path`, `data.init_args.dataset_path`, `logging.output_dir`, and `cache.cache_dir`. Multi-reference tasks also set `selected_control_indexes`. Split original images, near-duplicates, and content families consistently to prevent pair leakage.

## Launch

Run these commands from this directory:

```bash
# Single GPU
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
# Three GPUs
GPU_IDS=0,1,2 NUM_PROCESSES=3 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
# Prepare cache only
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --cache
# Use an existing matching cache
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --fit-no-cache
# Resume a specified training state
GPU_IDS=0 bash scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --resume /path/to/checkpoint-last
```

First check sample loading, reference/target alignment, finite losses, gradients, and save/resume on a small subset. `validation.enabled: false` is appropriate only for initial execution checks; it does not replace fixed held-out validation.

## Evidence and licensing

Record code/dependency revisions, weight hashes, sample manifests, global/micro batch sizes, accumulation steps, peak memory, and step time. Compare the base model, correct references, wrong references, and disabled LoRA; evaluate both requested edits and preservation of untargeted regions. A standardized quality benchmark and minimum hardware requirement have not been established.

Source provenance and licensing remain incomplete; see the [repository overview](../README.md). Base models, data, and dependencies retain their own terms.
