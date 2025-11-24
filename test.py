import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_from_disk
from tqdm import tqdm
import re
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def build_prompt(instruction, input_text=None):
    if input_text and len(input_text.strip()) > 0:
        return f"Instruction: {instruction}\nInput: {input_text}\nOutput:"
    else:
        return f"Instruction: {instruction}\nOutput:"

def generate_answer(model, tokenizer, instruction, input_text, max_new_tokens=256):
    prompt = build_prompt(instruction, input_text)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs.to(model.device),
            max_new_tokens=max_new_tokens,
            # temperature=0.7,
            # top_p=0.9,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )
    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 截取 "Output:" 后的部分
    if "Output:" in output_text:
        output_text = output_text.split("Output:")[-1].strip()
    return output_text

def numeric_match(pred, ref):
    """数值匹配准确率"""
    def extract_num(s):
        nums = re.findall(r"[-+]?\d*\.?\d+", s)
        return float(nums[-1]) if nums else None

    pnum, rnum = extract_num(pred), extract_num(ref)
    if pnum is None or rnum is None:
        return 0
    return abs(pnum - rnum) < 1e-3

def calculate_rouge(predictions, references):
    """计算 ROUGE 指标"""
    rouge = Rouge()
    try:
        scores = rouge.get_scores(predictions, references, avg=True)
        return scores
    except:
        # 如果出现错误，返回默认值
        return {'rouge-l': {'f': 0.0, 'p': 0.0, 'r': 0.0}}

def calculate_bleu(predictions, references):
    """计算 BLEU 指标"""
    smoothie = SmoothingFunction().method4
    bleu_scores = []

    scores = [
        sentence_bleu([r.split()], p.split(), smoothing_function=smoothie)
        for p, r in zip(predictions, references)
    ]
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description="评估 LoRA 微调模型性能")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--data_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--eval_size", type=int, default=200, help="评估样本数量")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--output_file", type=str, default=None, help="保存预测结果到文件")
    args = parser.parse_args()

    print("===> 加载模型中...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype= torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    print("===> 加载评估数据集...")
    dataset = load_from_disk(args.data_path)
    dataset = dataset.select(range(len(dataset) - args.eval_size, len(dataset))) # 怕前面的看过，取后面的
    print(f"共加载 {len(dataset)} 条样本")
    predictions = []
    references = []

    print("===> 开始推理...")
    for sample in tqdm(dataset, total=len(dataset)):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        ref_output = sample.get("output", "").strip()

        pred = generate_answer(model, tokenizer, instruction, input_text, args.max_new_tokens)
        predictions.append(pred)
        references.append(ref_output)


    # === 计算指标 ===
    print("===> 计算指标中...")

    rouge_result = calculate_rouge(predictions, references)
    bleu_score = calculate_bleu(predictions, references)

    # Exact Match
    exact_match = sum([p.strip() == r.strip() for p, r in zip(predictions, references)]) / len(predictions)
    numeric_acc = sum([numeric_match(p, r) for p, r in zip(predictions, references)]) / len(predictions)

    print("\n=== 📊 模型评估结果 ===")
    print(f"ROUGE-L F1: {rouge_result['rouge-l']['f']:.4f}")
    print(f"ROUGE-L Precision: {rouge_result['rouge-l']['p']:.4f}")
    print(f"ROUGE-L Recall: {rouge_result['rouge-l']['r']:.4f}")
    print(f"BLEU: {bleu_score:.4f}")
    print(f"Exact Match (EM): {exact_match*100:.2f}%")
    print(f"数值匹配准确率: {numeric_acc*100:.2f}%")
    print(f"评估样本数: {len(predictions)}")

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            for idx, (p, r, s) in enumerate(zip(predictions, references, dataset)):
                f.write(f"[{idx+1}] Instruction: {s.get('instruction','')}\n")
                f.write(f"Ref: {r}\n")
                f.write(f"Pred: {p}\n\n")
            f.write(f"\n=== 📊 模型评估结果 ===\n")
            f.write(f"ROUGE-L F1: {rouge_result['rouge-l']['f']:.4f}\n")
            f.write(f"ROUGE-L Precision: {rouge_result['rouge-l']['p']:.4f}\n")
            f.write(f"ROUGE-L Recall: {rouge_result['rouge-l']['r']:.4f}\n")
            f.write(f"BLEU: {bleu_score:.4f}\n")
            f.write(f"Exact Match (EM): {exact_match*100:.2f}%\n")
            f.write(f"数值匹配准确率: {numeric_acc*100:.2f}%\n")
            f.write(f"评估样本数: {len(predictions)}\n")
        print(f"结果已保存至 {args.output_file}")


if __name__ == "__main__":
    main()