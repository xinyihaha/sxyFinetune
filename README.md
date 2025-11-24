# Qwen2.5 LoRA 微调项目

本项目用于 LoRA 微调 Qwen2.5-7B、32B、72B 模型。**建议至少配备 4 张 A800-40G 显卡。**

---

## 文件说明

| 文件名                     | 说明                                                                                                          |
|---------------------------|-------------------------------------------------------------------------------------------------------------|
| `fintuning.py`            | 微调主文件                                                                                                  |
| `fintuning-checkpoint.py` | 备用 checkpoint 文件。适用于 72B 模型训练中断后恢复，避免显存溢出（OOM），参数用法与 `fintuning.py` 完全一致 |
| `getDataset.py`           | 用于下载数据集，默认下载到当前目录。数据集为 [AiNiklaus/school_math_0.25M](https://huggingface.co/datasets/AiNiklaus/school_math_0.25M)。如需更换数据集，请自行修改 `fintuning.py` 中的 `tokenize_function` 格式 | 251908条数据
| `README.md`               | 项目说明文件                                                                                                |

---

## 环境准备

- Python >= 3.10
- [modelscope](https://modelscope.cn/)（用于下载数据集）
- [transformers](https://github.com/huggingface/transformers)
- [tensorboard](https://www.tensorflow.org/tensorboard)
- [peft](https://github.com/huggingface/peft)
- [flash_attn](https://github.com/Dao-AILab/flash-attention)（可选）

---

## 简单微调示例

### 微调 72B 模型
```bash
python finetuning.py \
  --model_path "/1_data/renhuan.xia/Qwen2.5-72B-Instruct" \
  --output_dir "./Qwen2.5-72B-Instruct-Lora" \
  --train_dir "./qwen2.5-72b-lora-output-11-11" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --num_train_epochs 200 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --is_early_stop \
  --max_length 4096 \
  --attn_implementation flash_attention_2 \
  --quantization_load load_in_4bit \
  --plot_loss
  --patience 2

python3 evaluate.py \
  --model_path "./Qwen2.5-72B-Instruct-Lora" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --max_samples 2000 \
  --batch_size 8 \
  --attn_implementation flash_attention_2 \
  --output_file evaluation_results_72B.json


python3 evaluate.py \
  --model_path "/1_data/renhuan.xia/Qwen2.5-72B-Instruct" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --max_samples 2000 \
  --batch_size 8 \
  --attn_implementation flash_attention_2 \
  --output_file evaluation_results_72B.json

```

### 微调 32B 模型
```bash
python finetuning.py \
  --model_path "/1_data/renhuan.xia/Qwen2.5-32B-Instruct" \
  --output_dir "./Qwen2.5-32B-Instruct-Lora" \
  --train_dir "./qwen2.5-32b-lora-output-11-10" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --num_train_epochs 200 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --is_early_stop \
  --max_length 4096 \
  --attn_implementation flash_attention_2 \
  --quantization_load load_in_4bit \
  --plot_loss
  --patience 2
```

```bash
python finetuning.py \
  --model_path "/1_data/renhuan.xia/Qwen2.5-7B-Instruct" \
  --output_dir "./Qwen2.5-7B-Instruct-Lora" \
  --train_dir "./qwen2.5-7b-lora-output-11-12" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --num_train_epochs 200 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --is_early_stop \
  --max_length 4096 \
  --attn_implementation flash_attention_2 \
  --quantization_load load_in_4bit \
  --plot_loss
  --patience 2 &
```

```bash
python3 evaluate.py \
  --model_path "./Qwen2.5-32B-Instruct-Lora" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --max_samples 500 \
  --batch_size 8 \
  --attn_implementation flash_attention_2 \
  --output_file evaluation_results_32B_lora.json

python3 evaluate.py \
  --model_path "/1_data/renhuan.xia/Qwen2.5-72B-Instruct" \
  --data_path "/1_data/renhuan.xia/train/train" \
  --train_size 1000 \
  --eval_size 200 \
  --max_samples 500 \
  --batch_size 8 \
  --attn_implementation flash_attention_2 \
  --output_file evaluation_results_72B.json

```



---
## 注意事项
### 1.可视化训练过程
```bash
tensorboard --logdir "<你的 train_dir>/logs"

```

### 2.Checkpoint 恢复训练
- 若训练 72B 模型时中断，直接用 `fintuning.py` 加载 checkpoint 可能报显存不足（OOM），原因是会加载优化器等训练状态。
- 可使用 `fintuning-checkpoint.py`，参数用法一致。区别如下:
	- `fintuning.py`：加载所有训练状态（优化器、LR 等），从上次 step 继续训练
	- `fintuning-checkpoint.py`：仅加载模型参数，优化器等初始化，从 step 1 开始训练，但权重参数已是 checkpoint 的了
- 二者训练效果差异不大

---
## TODO
- [ ] 增加测试文件，用于评估微调模型性能