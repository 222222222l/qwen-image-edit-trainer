# Qwen Image Edit Trainer

一个从当前仓库中拆分出的独立子项目，只保留 `QwenImageEdit` 和 `QwenImageEditPlus` 两条训练管线，方便在其他服务器上直接拷贝、安装和复用。

## 项目结构

```text
qwen-image-edit-trainer/
├── configs/
│   ├── qwen_image_edit_minimal.yaml
│   └── qwen_image_edit_plus_minimal.yaml
├── scripts/
│   └── train.sh
├── src/qflux/
│   ├── data/
│   ├── losses/
│   ├── models/
│   ├── scheduler/
│   ├── trainer/
│   ├── utils/
│   └── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 保留内容

- `QwenImageEdit` 单控制图训练
- `QwenImageEditPlus` 多控制图训练
- LoRA 训练、cache、resume、validation 基础能力
- 最小启动脚本和两份最基础配置文件

## 不再保留的内容

- Flux 相关训练器
- DreamOmni2 相关训练器
- 原仓库里较复杂的动态配置生成脚本
- 与 Qwen image/edit 无关的示例和测试入口

## 环境安装

### 1. 创建 Python 环境

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. 安装匹配 CUDA 的 PyTorch

按你的服务器 CUDA 版本安装 `torch` 和 `torchvision`。下面只是示例，实际请按官方说明替换 CUDA 版本：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. 安装项目依赖

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. 可选安装

- `Qwen-Image-Edit-Plus` 若需要最新支持，建议直接安装最新 `diffusers`：

```bash
pip install --upgrade "git+https://github.com/huggingface/diffusers.git"
```

- 若环境尚未安装 `flash-attn`，建议按服务器 CUDA 和 PyTorch 版本单独安装。

## 数据集格式

### QwenImageEdit

支持常见的单控制图目录结构，例如：

```text
dataset_root/
├── training_images/
├── control_images/
└── captions/
```

也支持 CSV 数据集。

### QwenImageEditPlus

推荐使用多控制图目录结构：

```text
dataset_root/
├── output/
│   ├── 000.png
│   └── 000.txt
├── input1/
│   └── 000.png
├── input2/
│   └── 000.png
└── input3/
    └── 000.png
```

- `output/*.png` 是目标图
- `output/*.txt` 是提示词
- `input1/input2/...` 是控制图

## 最基础配置

### 单控制图

配置文件：`configs/qwen_image_edit_minimal.yaml`

需要至少改这几项：

- `model.pretrained_model_name_or_path`
- `data.init_args.dataset_path`
- `logging.output_dir`
- `cache.cache_dir`

### 多控制图

配置文件：`configs/qwen_image_edit_plus_minimal.yaml`

需要至少改这几项：

- `model.pretrained_model_name_or_path`
- `data.init_args.dataset_path`
- `data.init_args.selected_control_indexes`
- `logging.output_dir`
- `cache.cache_dir`

## 训练方式

### 1. 单卡训练

```bash
cd qwen-image-edit-trainer
GPU_IDS=0 ./scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
```

### 2. 多卡训练

```bash
cd qwen-image-edit-trainer
GPU_IDS=0,1,2 NUM_PROCESSES=3 ./scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml
```

### 3. 先做 cache

```bash
cd qwen-image-edit-trainer
GPU_IDS=0,1 ./scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --cache
```

### 4. 跳过 cache 直接 fit

```bash
cd qwen-image-edit-trainer
GPU_IDS=0,1 ./scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --fit-no-cache
```

### 5. 指定恢复训练

```bash
cd qwen-image-edit-trainer
GPU_IDS=0,1 ./scripts/train.sh configs/qwen_image_edit_plus_minimal.yaml --resume /path/to/checkpoint-last
```

## 配置建议

- `train.max_train_steps: null` 表示按 `num_epochs` 自动计算总步数
- `checkpoint.save_every_n_steps: null` 表示关闭按 step 保存
- `checkpoint.save_every_n_epochs: 1` 表示每个 epoch 保存一次
- `validation.enabled: false` 是最稳妥的起步配置，先确认训练跑通再打开
- `logging.report_to: tensorboard` 是最小依赖方案

## 迁移到其他服务器

只需打包下面这个目录即可：

```text
qwen-image-edit-trainer/
```

迁移后重新执行：

```bash
pip install -r requirements.txt
pip install -e .
```

然后修改 `configs/*.yaml` 中的模型路径、数据路径和输出路径即可开始训练。
