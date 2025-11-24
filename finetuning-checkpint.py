import argparse
import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training, PeftModel
from datasets import load_from_disk
import torch.nn.functional as F

def main():
    parser = argparse.ArgumentParser(description="LoRA 微调")
    parser.add_argument("--model_path", type=str, required=True, help="基础模型路径或ID")
    parser.add_argument("--checkpoint_path", type=str,default=None, help="checkpoint路径")
    parser.add_argument("--output_dir", type=str, required=True, help="lora模型输出目录")
    parser.add_argument("--train_dir", type=str, required=True, help="训练信息输出目录")
    parser.add_argument("--data_path", type=str, required=True, help="训练数据路径, huggingface格式数据集")
    parser.add_argument("--train_size", type=int, default=1000, help="训练样本数")
    parser.add_argument("--eval_size", type=int, default=200, help="验证样本数")
    parser.add_argument("--num_train_epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="学习率")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1, help="训练阶段每张GPU的batch size")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1, help="验证阶段每张GPU的batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="多少个step更新一次参数")
    parser.add_argument("--logging_steps", type=int, default=1, help="日志步数")
    parser.add_argument("--save_steps", type=int, default=50, help="checkpoint保存步数")
    parser.add_argument("--is_gradient_checkpointing_enable", action='store_true', help="是否开启梯度检查点")
    parser.add_argument("--is_early_stop", action='store_true', help="是否开启 early_stop")
    parser.add_argument("--eval_steps", type=int, default=50, help="验证步数, 要是save_steps的倍数")
    parser.add_argument("--patience", type=int, default=2, help="Early stopping patience")
    parser.add_argument("--plot_loss",action='store_true', help="绘制loss图")

    parser.add_argument("--no_max_padding", action='store_true', help="不强制把数据padding成最大序列长度")
    parser.add_argument("--max_length", type=int, default=4096, help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--lora_target_modules",
                        type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                        help="LoRA应用的模块名称, 用逗号分隔, 可选的有 q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj")
    parser.add_argument("--attn_implementation",
                        type=str,
                        choices=["eager", "sdpa", "flash_attention", "flash_attention_2", "None"],
                        default=None,
                        help="选择注意力实现方式: eager, sdpa, flash_attention, flash_attention_2 或 None")
    parser.add_argument("--quantization_load",
                        type=str,
                        choices=["load_in_8bit", "load_in_4bit", "None"],
                        default=None,
                        help="量化加载权重, 非训练权重会量化")
    args = parser.parse_args()

    # 加载分词器与数据集
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    dataset = load_from_disk(args.data_path)

    def tokenize_function(example):
        # 根据 school_math_0.25M 数据集的格式调整
        # 你需要查看数据集的实际结构来调整这个函数
        if 'instruction' in example and 'output' in example:
            # 如果数据集已经有 instruction 格式
            text = f"Instruction: {example['instruction']}\nInput: {example.get('input', '')}\nOutput: {example['output']}"
        elif 'question' in example and 'answer' in example:
            # 如果是问答格式
            text = f"Instruction: 请解答以下数学问题\nInput: {example['question']}\nOutput: {example['answer']}"
        else:
            # 默认处理，你需要根据实际数据结构调整
            text = f"Instruction: 请解答数学问题\nInput: {example.get('input', '')}\nOutput: {example.get('output', '')}"

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding= True if args.no_max_padding else 'max_length',
            return_tensors=None,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    dataset = dataset.select(range(args.train_size + args.eval_size))
    tokenized_dataset = dataset.map(tokenize_function, remove_columns=dataset.column_names)
    train_dataset = tokenized_dataset.select(range(args.train_size))
    eval_dataset = tokenized_dataset.select(range(args.train_size, args.train_size + args.eval_size))

    # LoRA 配置
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    )

    # 模型加载
    bnb_config = None

    if args.quantization_load == "load_in_8bit":
        bnb_config = BitsAndBytesConfig(
        load_in_8bit=True
        )
    elif args.quantization_load == "load_in_4bit":
        bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        trust_remote_code=True,
        quantization_config = bnb_config,
        attn_implementation = args.attn_implementation,
    )

    if args.is_gradient_checkpointing_enable:
        model.gradient_checkpointing_enable()

    if args.quantization_load is not None:
        model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, args.checkpoint_path, is_trainable=True)
    model.print_trainable_parameters()    # 打印可训练参数数量，确认绝大部分参数被冻结

    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.train_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_dir=args.train_dir+"/logs",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_strategy = "steps",
        bf16=True,
        optim="adamw_torch",
        report_to="tensorboard",
        save_total_limit=1,
        eval_strategy="steps" if args.is_early_stop else "no",
        eval_steps=args.eval_steps if args.is_early_stop else None,
        # load_best_model_at_end=True if args.is_early_stop else False,
        metric_for_best_model="eval_loss" if args.is_early_stop else None,
        greater_is_better=False if args.is_early_stop else None
    )

    # 初始化训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if args.is_early_stop else None,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)] if args.is_early_stop else None
    )

    trainer.train()

    # 保存模型
    model.save_pretrained(args.output_dir)
    print(f"微调结束, lora模型保存在{args.output_dir}")

    # 画图
    if args.plot_loss:
        import matplotlib.pyplot as plt
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        import numpy as np
        import os
        from scipy.ndimage import gaussian_filter1d
        def plot_tensorboard_loss_smooth(log_dir, save_path=None, smooth_sigma=1):
            plt.style.use('seaborn-v0_8-whitegrid')  # 使用seaborn样式
            plt.rcParams['figure.dpi'] = 300
            plt.rcParams['savefig.dpi'] = 400
            plt.rcParams['font.family'] = 'DejaVu Sans'  # 确保字体支持中文

            # 创建事件累积器
            event_acc = EventAccumulator(log_dir)
            event_acc.Reload()

            if 'scalars' in event_acc.Tags():
                scalars = event_acc.Tags()['scalars']

                # 创建图表
                fig, ax = plt.subplots(figsize=(16, 9))  # 16:9 宽屏比例

                # 读取并绘制训练loss
                if 'train/loss' in scalars:
                    train_events = event_acc.Scalars('train/loss')
                    train_steps = [e.step for e in train_events]
                    train_loss = [e.value for e in train_events]

                    # 应用平滑
                    if smooth_sigma > 0 and len(train_loss) > 10:
                        train_loss_smooth = gaussian_filter1d(train_loss, sigma=smooth_sigma)
                        ax.plot(train_steps, train_loss_smooth,
                            label='Train Loss (Smoothed)', color='#1f77b4', linewidth=2.5)
                        # 同时绘制原始数据的半透明线条
                        ax.plot(train_steps, train_loss,
                            label='Train Loss (Raw)', color='#1f77b4', alpha=0.3, linewidth=1)
                    else:
                        ax.plot(train_steps, train_loss,
                            label='Train Loss', color='#1f77b4', linewidth=2.5)

                # 读取并绘制验证loss
                if 'eval/loss' in scalars:
                    eval_events = event_acc.Scalars('eval/loss')
                    eval_steps = [e.step for e in eval_events]
                    eval_loss = [e.value for e in eval_events]

                    if smooth_sigma > 0 and len(eval_loss) > 10:
                        eval_loss_smooth = gaussian_filter1d(eval_loss, sigma=smooth_sigma)
                        ax.plot(eval_steps, eval_loss_smooth,
                            label='Eval Loss (Smoothed)', color='#d62728', linewidth=2.5)
                        ax.plot(eval_steps, eval_loss,
                            label='Eval Loss (Raw)', color='#d62728', alpha=0.3, linewidth=1)
                    else:
                        ax.plot(eval_steps, eval_loss,
                            label='Eval Loss', color='#d62728', linewidth=2.5)

                # 美化图表
                ax.set_xlabel('Training Steps', fontsize=14, fontweight='bold')
                ax.set_ylabel('Loss Value', fontsize=14, fontweight='bold')
                ax.set_title('Model Training and Evaluation Loss',
                            fontsize=16, fontweight='bold', pad=20)

                # 设置图例
                ax.legend(fontsize=12, loc='best', framealpha=0.95,
                        fancybox=True, shadow=True)

                # 网格和样式
                ax.grid(True, alpha=0.5, linestyle='-', linewidth=0.8)
                ax.set_axisbelow(True)  # 网格在数据下面

                # 设置边框
                for spine in ax.spines.values():
                    spine.set_linewidth(1.2)

                # 保存高清图片
                if save_path:
                    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
                    base_name = os.path.splitext(save_path)[0]
                    # 可选：保存为SVG（矢量格式）
                    plt.savefig(f"{base_name}.svg", bbox_inches='tight',
                            facecolor='white', edgecolor='none')

                    print(f"图片保存在: {base_name}.svg")

                plt.tight_layout()
                plt.show()

            else:
                print("没有找到scalar数据")

            # 使用示例 - 带平滑处理
        plot_tensorboard_loss_smooth(
            f'{args.train_dir}/logs',
            save_path=f'{args.train_dir}/loss.png',
            smooth_sigma=1  # 平滑程度，0表示不平滑
        )

if __name__ == "__main__":
    main()
