import argparse
import os
import glob
import time
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    TrainerCallback,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import load_from_disk
import torch.nn.functional as F

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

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
    parser.add_argument("--logging_steps", type=int, default=10, help="日志步数（建议设为10-50以减少IO开销，默认10）")
    parser.add_argument("--save_steps", type=int, default=50, help="checkpoint保存步数（减少保存频率可加速）")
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
        if not args.no_max_padding:
            tokenized["attention_mask"] = torch.ones((1, len(tokenized["input_ids"])), dtype=torch.int8)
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

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()    # 打印可训练参数数量，确认绝大部分参数被冻结

    # 显存优化回调：当 eval_steps 和 save_steps 相同时，顺序执行并清理显存
    class MemoryOptimizationCallback(TrainerCallback):
        """显存优化回调：在评估和保存时清理显存，避免同时执行导致OOM"""
        
        def __init__(self, eval_steps, save_steps):
            self.eval_steps = eval_steps
            self.save_steps = save_steps
            self.should_eval_and_save = (eval_steps is not None and eval_steps == save_steps)
            if self.should_eval_and_save:
                print(f"⚠️  检测到 eval_steps ({eval_steps}) 和 save_steps ({save_steps}) 相同")
                print(f"   将启用显存优化：评估和保存顺序执行，并在执行前后清理显存")
        
        def on_step_end(self, args, state, control, model=None, **kwargs):
            """在每个训练步骤结束时检查是否需要评估和保存"""
            if not self.should_eval_and_save:
                return
            
            current_step = state.global_step
            
            # 如果当前步需要评估和保存
            if current_step % self.save_steps == 0:
                # 在评估前清理显存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
        
        def on_evaluate_begin(self, args, state, control, model=None, **kwargs):
            """评估开始前清理显存"""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        def on_evaluate_end(self, args, state, control, model=None, **kwargs):
            """评估结束后清理显存，为保存做准备"""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                # 额外等待一下，确保显存完全释放
                time.sleep(0.5)  # 短暂延迟，让显存有时间释放
        
        def on_save_begin(self, args, state, control, model=None, **kwargs):
            """保存开始前再次清理显存"""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        def on_save_end(self, args, state, control, model=None, **kwargs):
            """保存结束后清理显存"""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.train_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_dir=args.train_dir+"/logs",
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
        greater_is_better=False if args.is_early_stop else None,
        # 加速优化：增加数据加载并行度
        dataloader_num_workers=4,  # 增加worker数量加速数据加载
        dataloader_pin_memory=True,  # 使用pin_memory加速数据传输
        # 加速优化：减少IO开销（减少日志频率）
        logging_steps=max(args.logging_steps, 10),  # 至少每10步记录一次，减少IO开销
    )

    # 准备回调函数
    callbacks = []
    if args.is_early_stop:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))
    
    # 添加显存优化回调（当 eval_steps 和 save_steps 相同时特别重要）
    eval_steps = args.eval_steps if args.is_early_stop else None
    callbacks.append(MemoryOptimizationCallback(eval_steps, args.save_steps))
    
    # 检查是否已经完成训练（output_dir 已存在且包含模型文件）
    def check_training_completed(output_dir):
        """检查训练是否已完成"""
        import os  # 在函数内部显式导入 os
        if not os.path.exists(output_dir):
            return False
        
        # 检查是否包含必要的模型文件
        required_files = ["config.json"]
        has_model_files = any(os.path.exists(os.path.join(output_dir, f)) for f in required_files)
        
        # 检查是否有模型权重文件（.bin, .safetensors, 或 pytorch_model.bin）
        model_files = [
            "pytorch_model.bin",
            "model.safetensors",
            "adapter_model.bin",
            "adapter_model.safetensors"
        ]
        has_weights = any(os.path.exists(os.path.join(output_dir, f)) for f in model_files)
        
        return has_model_files and has_weights
    
    # 如果已经完成训练，跳过训练步骤
    if check_training_completed(args.output_dir):
        print(f"✓ 检测到模型已存在于 {args.output_dir}")
        print("   训练已完成，跳过训练步骤")
        print(f"   如需重新训练，请删除或重命名输出目录: {args.output_dir}")
    else:
        # 初始化训练器
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset if args.is_early_stop else None,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
            callbacks=callbacks if callbacks else None
        )

        # 从 train_dir 查找checkpoint并训练
        resume_from_checkpoint = None
        train_dir = os.path.abspath(args.train_dir)
        
        if os.path.exists(train_dir):
            checkpoint_dirs = glob.glob(os.path.join(train_dir, "checkpoint-*"))
            if checkpoint_dirs:
                def get_checkpoint_step(path):
                    try:
                        return int(os.path.basename(path).split("-")[-1])
                    except (ValueError, IndexError):
                        return 0
                checkpoint_dirs.sort(key=get_checkpoint_step)
                resume_from_checkpoint = checkpoint_dirs[-1]
                print(f"找到 checkpoint，从 {resume_from_checkpoint} 恢复训练")
            else:
                print("未找到 checkpoint，从头开始训练")
        else:
            print("训练目录不存在，从头开始训练")
        
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        
        # 保存模型前清理显存
        print("训练完成，开始保存模型...")
        del trainer  # 删除训练器释放显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # 合并 LoRA 权重
        print("合并 LoRA 权重...")
        merged_model = model.merge_and_unload()
        del model  # 删除原始模型释放显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # 反量化（如果需要）
        if args.quantization_load is not None:
            print("反量化模型（在 CPU 上进行以避免显存溢出）...")
            # 将模型移到 CPU 进行反量化，避免显存溢出
            merged_model = merged_model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            merged_model = merged_model.dequantize()
            print("反量化完成")
        
        # 转换数据类型并保存
        print("转换模型数据类型并保存...")
        merged_model = merged_model.to(torch.bfloat16)
        merged_model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"微调结束，模型保存在{args.output_dir}")

       # 画图
    if args.plot_loss:
        import matplotlib.pyplot as plt
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        import numpy as np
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
