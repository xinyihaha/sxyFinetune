import argparse
import re
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk
from tqdm import tqdm
import json

# 可选依赖：ROUGE 和 BLEU
try:
    from rouge import Rouge
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("警告: rouge 未安装，ROUGE 指标将不可用。安装: pip install rouge")

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    BLEU_AVAILABLE = True
except ImportError:
    BLEU_AVAILABLE = False
    print("警告: nltk 未安装，BLEU 指标将不可用。安装: pip install nltk")

def build_prompt(instruction, input_text=None):
    """构建 prompt，处理 input 为空的情况"""
    if input_text and len(input_text.strip()) > 0:
        return f"Instruction: {instruction}\nInput: {input_text}\nOutput:"
    else:
        return f"Instruction: {instruction}\nOutput:"

def extract_number(text):
    """从文本中提取数字（支持整数、小数、分数）"""
    # 移除常见的中文标点和说明文字
    text = text.strip()
    
    # 尝试提取最后一个数字（通常是答案）
    # 匹配整数、小数、分数
    patterns = [
        r'(-?\d+\.?\d*)',  # 整数或小数
        r'(\d+/\d+)',  # 分数
    ]
    
    numbers = []
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            numbers.extend(matches)
    
    # 如果找到数字，返回最后一个（通常是答案）
    if numbers:
        try:
            # 尝试转换为浮点数
            last_num = numbers[-1]
            if '/' in last_num:
                # 处理分数
                parts = last_num.split('/')
                return float(parts[0]) / float(parts[1])
            return float(last_num)
        except:
            pass
    
    return None

def normalize_answer(text):
    """标准化答案文本，用于精确匹配"""
    # 移除多余空格、标点
    text = re.sub(r'\s+', ' ', text.strip())
    # 移除常见的答案前缀
    text = re.sub(r'^(答案|答|结果是|等于|为)[：:]\s*', '', text, flags=re.IGNORECASE)
    return text.strip()

def exact_match(pred, gold):
    """完全匹配"""
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    return pred_norm == gold_norm

def number_match(pred, gold):
    """数值匹配（提取数字进行比较）"""
    pred_num = extract_number(pred)
    gold_num = extract_number(gold)
    
    if pred_num is None or gold_num is None:
        return False
    
    # 允许小的浮点误差
    return abs(pred_num - gold_num) < 1e-6

def contains_answer(pred, gold):
    """检查预测答案是否包含正确答案"""
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    
    # 提取数字进行比较
    pred_num = extract_number(pred)
    gold_num = extract_number(gold)
    
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) < 1e-6
    
    # 文本包含检查
    return gold_norm in pred_norm or pred_norm in gold_norm

def calculate_rouge(predictions, references):
    """计算 ROUGE 指标"""
    if not ROUGE_AVAILABLE:
        return None
    
    rouge = Rouge()
    try:
        scores = rouge.get_scores(predictions, references, avg=True)
        return scores
    except Exception as e:
        print(f"计算 ROUGE 时出错: {e}")
        return None

def calculate_bleu(predictions, references):
    """计算 BLEU 指标"""
    if not BLEU_AVAILABLE:
        return None
    
    try:
        smoothie = SmoothingFunction().method4
        scores = [
            sentence_bleu([r.split()], p.split(), smoothing_function=smoothie)
            for p, r in zip(predictions, references)
        ]
        return sum(scores) / len(scores) if scores else 0.0
    except Exception as e:
        print(f"计算 BLEU 时出错: {e}")
        return None

def evaluate_model(model, tokenizer, dataset, max_samples=None, max_new_tokens=512, batch_size=1):
    """评估模型在数据集上的表现（支持批处理加速）"""
    model.eval()

    dataset_size = len(dataset)
    if dataset_size == 0:
        print("数据集为空，跳过评估")
        return {
            'exact_match': 0,
            'number_match': 0,
            'contains_answer': 0,
            'total': 0,
            'details': [],
            'exact_match_acc': 0.0,
            'number_match_acc': 0.0,
            'contains_answer_acc': 0.0,
        }

    if max_samples:
        dataset_size = min(max_samples, dataset_size)

    results = {
        'exact_match': 0,
        'number_match': 0,
        'contains_answer': 0,
        'total': 0,
        'details': []
    }

    print(f"开始评估，共 {dataset_size} 个样本...")

    device = model.device
    batch_size = max(1, batch_size)
    num_batches = math.ceil(dataset_size / batch_size)

    with torch.no_grad():
        for batch_start in tqdm(range(0, dataset_size, batch_size), desc="评估中", total=num_batches):
            batch_end = min(dataset_size, batch_start + batch_size)

            batch_prompts = []
            batch_questions = []
            batch_gold_answers = []

            for idx in range(batch_start, batch_end):
                example = dataset[idx]
                
                # 支持多种数据格式
                if 'question' in example and 'answer' in example:
                    instruction = "请解答以下数学问题"
                    input_text = example['question']
                    gold_answer = example['answer']
                elif 'instruction' in example and 'input' in example and 'output' in example:
                    instruction = example['instruction']
                    input_text = example.get('input', '')
                    gold_answer = example['output']
                else:
                    continue
                
                # 使用 build_prompt 函数构建 prompt
                prompt = build_prompt(instruction, input_text)
                
                batch_prompts.append(prompt)
                batch_questions.append(input_text if input_text else instruction)
                batch_gold_answers.append(gold_answer)

            if not batch_prompts:
                continue

            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )
            attention_mask = inputs["attention_mask"]
            input_lengths = attention_mask.sum(dim=1).tolist()
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                # temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            outputs = outputs.detach().cpu()

            for i, (question, gold_answer) in enumerate(zip(batch_questions, batch_gold_answers)):
                input_len = int(input_lengths[i])
                generated_ids = outputs[i][input_len:]
                
                if generated_ids.numel() == 0:
                    pred_answer = ""
                else:
                    pred_answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                    # 如果输出中包含 "Output:"，提取其后的部分（兼容 test.py 的逻辑）
                    if "Output:" in pred_answer:
                        pred_answer = pred_answer.split("Output:")[-1].strip()

                em = exact_match(pred_answer, gold_answer)
                nm = number_match(pred_answer, gold_answer)
                ca = contains_answer(pred_answer, gold_answer)

                results['exact_match'] += em
                results['number_match'] += nm
                results['contains_answer'] += ca
                results['total'] += 1
                results['details'].append({
                    'question': question,
                    'gold_answer': gold_answer,
                    'pred_answer': pred_answer,
                    'exact_match': em,
                    'number_match': nm,
                    'contains_answer': ca
                })

    if results['total'] > 0:
        results['exact_match_acc'] = results['exact_match'] / results['total']
        results['number_match_acc'] = results['number_match'] / results['total']
        results['contains_answer_acc'] = results['contains_answer'] / results['total']
        
        # 计算 ROUGE 和 BLEU（如果可用）
        predictions = [d['pred_answer'] for d in results['details']]
        references = [d['gold_answer'] for d in results['details']]
        
        rouge_result = calculate_rouge(predictions, references)
        bleu_score = calculate_bleu(predictions, references)
        
        results['rouge'] = rouge_result
        results['bleu'] = bleu_score
    else:
        results['exact_match_acc'] = 0.0
        results['number_match_acc'] = 0.0
        results['contains_answer_acc'] = 0.0
        results['rouge'] = None
        results['bleu'] = None

    return results

def main():
    parser = argparse.ArgumentParser(description="评估微调后的数学问题模型")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径（微调后的模型）")
    parser.add_argument("--data_path", type=str, required=True, help="测试数据集路径")
    parser.add_argument("--train_size", type=int, default=0, help="训练集样本数（用于跳过训练集）")
    parser.add_argument("--eval_size", type=int, default=0, help="验证集样本数（用于跳过验证集）")
    parser.add_argument("--max_samples", type=int, default=None, help="最大评估样本数（None表示全部测试集）")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="生成的最大token数")
    parser.add_argument("--batch_size", type=int, default=4, help="评估时的批大小")
    parser.add_argument("--output_file", type=str, default=None, help="结果保存路径（JSON格式）")
    parser.add_argument("--device", type=str, default="cuda", help="设备（cuda/cpu）")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["eager", "sdpa", "flash_attention", "flash_attention_2", "none"],
        help="注意力实现方式（默认 flash_attention_2，可加速推理）"
    )
    args = parser.parse_args()
    
    # 加载模型和分词器
    print(f"加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token  # 设置 pad_token
    attn_impl = None if args.attn_implementation.lower() == "none" else args.attn_implementation
    model_kwargs = {
        "device_map": "auto" if args.device == "cuda" else None,
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if args.device == "cuda" else torch.float32,
    }
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            **model_kwargs,
        )
    except ValueError as exc:
        if attn_impl and "flash" in attn_impl.lower():
            print(f"⚠️ FlashAttention 不可用，回退到默认注意力实现。错误信息: {exc}")
            model_kwargs.pop("attn_implementation", None)
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                **model_kwargs,
            )
        else:
            raise
    
    if args.device == "cpu":
        model = model.to(args.device)
    
    # 加载数据集
    print(f"加载数据集: {args.data_path}")
    dataset = load_from_disk(args.data_path)
    
    # 跳过训练集和验证集，只评估测试集
    train_size = args.train_size
    eval_size = args.eval_size
    test_start_idx = train_size + eval_size
    
    if test_start_idx > 0:
        if test_start_idx >= len(dataset):
            print(f"警告: 数据集总样本数 ({len(dataset)}) 小于 train_size + eval_size ({test_start_idx})")
            print("将评估所有可用样本")
            test_dataset = dataset
        else:
            test_dataset = dataset.select(range(test_start_idx, len(dataset)))
            print(f"跳过训练集 ({train_size} 个样本) 和验证集 ({eval_size} 个样本)")
            print(f"测试集起始索引: {test_start_idx}, 测试集样本数: {len(test_dataset)}")
    else:
        test_dataset = dataset
        print("未指定 train_size 和 eval_size，将评估整个数据集")
    
    # 评估
    results = evaluate_model(
        model,
        tokenizer,
        test_dataset,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    
    # 打印结果
    print("\n" + "="*60)
    print("📊 模型评估结果")
    print("="*60)
    print(f"总样本数: {results['total']}")
    print(f"\n【基础指标】")
    print(f"完全匹配准确率 (Exact Match): {results['exact_match_acc']:.4f} ({results['exact_match']}/{results['total']})")
    print(f"数值匹配准确率 (Number Match): {results['number_match_acc']:.4f} ({results['number_match']}/{results['total']})")
    print(f"包含答案准确率 (Contains Answer): {results['contains_answer_acc']:.4f} ({results['contains_answer']}/{results['total']})")
    
    # 打印 ROUGE 和 BLEU（如果可用）
    if results.get('rouge') is not None:
        print(f"\n【ROUGE 指标】")
        rouge = results['rouge']
        print(f"ROUGE-L F1: {rouge['rouge-l']['f']:.4f}")
        print(f"ROUGE-L Precision: {rouge['rouge-l']['p']:.4f}")
        print(f"ROUGE-L Recall: {rouge['rouge-l']['r']:.4f}")
    
    if results.get('bleu') is not None:
        print(f"\n【BLEU 指标】")
        print(f"BLEU Score: {results['bleu']:.4f}")
    
    print("="*60)
    
    # 保存结果
    if args.output_file:
        # 移除 details 中的详细信息以节省空间（可选）
        output_results = {
            'total': results['total'],
            'exact_match': results['exact_match'],
            'number_match': results['number_match'],
            'contains_answer': results['contains_answer'],
            'exact_match_acc': results['exact_match_acc'],
            'number_match_acc': results['number_match_acc'],
            'contains_answer_acc': results['contains_answer_acc'],
            'rouge': results.get('rouge'),
            'bleu': results.get('bleu'),
            'details': results['details']  # 包含所有详细信息
        }
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(output_results, f, ensure_ascii=False, indent=2)
        print(f"\n详细结果已保存到: {args.output_file}")

if __name__ == "__main__":
    main()
