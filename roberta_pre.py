import torch
from torch.utils.data import DataLoader
from transformers import RobertaTokenizerFast, RobertaForQuestionAnswering
import json
import numpy as np
from tqdm.auto import tqdm
import collections
import re
from collections import Counter

"""
采用 RoBERTa 模型预测在 SQuAD 1.1 任务上的答案并做详细评估
"""

# --- 1. 自定义 Dataset 类 ---
class SquadDatasetForPrediction:
    def __init__(self, tokenizer, file_path, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = self._load_data(file_path)

    def _load_data(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as reader:
            input_data = json.load(reader)["data"]

        examples = []
        for entry in input_data:
            for paragraph in entry["paragraphs"]:
                context = paragraph["context"]
                for qa in paragraph["qas"]:
                    qid = qa["id"]
                    question = qa["question"]
                    
                    # 保存答案信息用于评估
                    answers = qa.get("answers", [])
                    example_data = {
                        "id": qid,
                        "question": question,
                        "context": context,
                        "answers": answers  # 保存真实答案用于评估
                    }
                    examples.append(example_data)
        return examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        question = example["question"]
        context = example["context"]

        # 使用 tokenizer 编码 question 和 context
        tokenized = self.tokenizer(
            question,
            context,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        offset_mapping = tokenized["offset_mapping"].squeeze(0)

        # 注意：这里不返回 answers，避免批处理错误
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "id": example["id"],
            "context": context,
            "question": question,
            "offset_mapping": offset_mapping,
            # 移除了 "answers" 字段
        }

# --- 2. 自定义 collate_fn 函数 ---
def squad_collate_fn(batch):
    """自定义批处理函数，处理不同长度的字段"""
    collated_batch = {}
    
    # 处理张量数据
    for key in ["input_ids", "attention_mask", "offset_mapping"]:
        if key in batch[0]:
            collated_batch[key] = torch.stack([item[key] for item in batch])
    
    # 处理非张量数据
    for key in ["id", "context", "question"]:
        if key in batch[0]:
            collated_batch[key] = [item[key] for item in batch]
    
    return collated_batch

# --- 3. 预测函数（使用自定义collate_fn）---
def predict(model, tokenizer, dataset, device, n_best_size=20, max_answer_length=30):
    """
    对数据集进行预测
    """
    dataloader = DataLoader(
        dataset, 
        batch_size=16, 
        shuffle=False,
        collate_fn=squad_collate_fn  # 使用自定义collate函数
    )
    model.to(device)
    model.eval()

    all_predictions = collections.OrderedDict()
    all_nbest = collections.OrderedDict()

    with torch.no_grad():
        for _ , batch in enumerate(tqdm(dataloader, desc="Predicting")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            example_ids = batch["id"]
            offset_mappings = batch["offset_mapping"]
            contexts = batch["context"]
            questions = batch["question"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            # 将 logits 转换为 CPU 张量
            start_logits = start_logits.detach().cpu().numpy()
            end_logits = end_logits.detach().cpu().numpy()

            # 处理每个样本
            for i in range(start_logits.shape[0]):
                example_id = example_ids[i]
                offset_mapping = offset_mappings[i]
                context = contexts[i]
                question = questions[i]
                start_logit = start_logits[i]
                end_logit = end_logits[i]

                # 找到 top-n 个 start 和 end 位置
                start_indexes = np.argsort(start_logit)[::-1][:n_best_size].tolist()
                end_indexes = np.argsort(end_logit)[::-1][:n_best_size].tolist()

                valid_answers = []
                for start_index in start_indexes:
                    for end_index in end_indexes:
                        # 检查有效性
                        if start_index >= len(offset_mapping) or end_index >= len(offset_mapping):
                            continue
                        if offset_mapping[start_index] is None or offset_mapping[end_index] is None:
                            continue
                        if start_index > end_index:
                            continue
                        length = end_index - start_index + 1
                        if length > max_answer_length:
                            continue
                        
                        # 获取原始文本中的答案
                        start_char = offset_mapping[start_index][0].item()
                        end_char = offset_mapping[end_index][1].item()
                        
                        predicted_answer = context[start_char:end_char]
                        
                        # 计算得分
                        score = start_logit[start_index] + end_logit[end_index]
                        valid_answers.append({
                            "text": predicted_answer,
                            "start_char": start_char,
                            "end_char": end_char,
                            "score": score
                        })

                # 按得分排序，选择最佳答案
                if valid_answers:
                    valid_answers = sorted(valid_answers, key=lambda x: x["score"], reverse=True)
                    best_answer = valid_answers[0]["text"]
                    all_predictions[example_id] = best_answer
                    all_nbest[example_id] = [
                        {"text": ans["text"], "probability": float(ans["score"])} for ans in valid_answers[:n_best_size]
                    ]
                else:
                    # 如果没有有效答案，返回空字符串
                    all_predictions[example_id] = ""
                    all_nbest[example_id] = []

    return all_predictions, all_nbest

# --- 4. 评估函数 ---
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(".,!?\"'`;:-()[]{}")
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths) if scores_for_ground_truths else 0

def evaluate_squad_metrics(predictions, dataset):
    """
    计算SQuAD评估指标
    Args:
        predictions: 预测结果字典 {qid: predicted_answer}
        dataset: 数据集对象，包含真实答案
    Returns:
        EM和F1分数
    """
    exact_matches = 0
    f1_scores = []
    total_questions = len(predictions)
    
    print(f"\n开始评估 {total_questions} 个问题...")
    
    for qid, pred_answer in tqdm(predictions.items(), desc="Evaluating"):
        # 在数据集中找到对应的真实答案
        true_answers = []
        for example in dataset.examples:
            if example["id"] == qid:
                true_answers = [ans["text"] for ans in example["answers"]]
                break
        
        if not true_answers:
            # print(f"警告: 未找到问题 {qid} 的真实答案")
            continue
            
        # 计算指标
        exact_match = metric_max_over_ground_truths(exact_match_score, pred_answer, true_answers)
        f1 = metric_max_over_ground_truths(f1_score, pred_answer, true_answers)
        
        exact_matches += exact_match
        f1_scores.append(f1)
    
    # 计算平均分数
    evaluated_count = len(f1_scores)
    em_score = 100.0 * exact_matches / evaluated_count if evaluated_count > 0 else 0
    f1_score_avg = 100.0 * sum(f1_scores) / evaluated_count if evaluated_count > 0 else 0
    
    return {
        "exact_match": em_score,
        "f1": f1_score_avg,
        "total_questions": total_questions,
        "evaluated_questions": evaluated_count
    }

# --- 5. 单条问题预测函数 ---
def predict_single_question(model, tokenizer, question, context, device):
    """
    预测单个问题的答案
    """
    model.to(device)
    model.eval()
    
    # 编码输入
    inputs = tokenizer(
        question,
        context,
        truncation=True,
        max_length=512,
        padding="max_length",
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    offset_mapping = inputs["offset_mapping"].squeeze(0)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        start_logits = outputs.start_logits
        end_logits = outputs.end_logits
    
    # 找到最佳答案
    start_index = torch.argmax(start_logits).item()
    end_index = torch.argmax(end_logits).item()
    
    # 获取答案文本
    if start_index < len(offset_mapping) and end_index < len(offset_mapping):
        start_char = offset_mapping[start_index][0].item()
        end_char = offset_mapping[end_index][1].item()
        answer = context[start_char:end_char]
    else:
        answer = ""
    
    return answer, start_index, end_index

def interactive_predict():
    """
    交互式预测模式
    """
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model_path = "/home/xh/yxh/XianYu/Robeta1118/roberta_squad1.1_finetuned"
    
    print("加载模型和分词器...")
    tokenizer = RobertaTokenizerFast.from_pretrained(model_path)
    model = RobertaForQuestionAnswering.from_pretrained(model_path)
    
    print("进入交互式预测模式（输入'quit'退出）")
    while True:
        print("\n" + "="*50)
        context = input("请输入上下文文本: ")
        if context.lower() == 'quit':
            break
            
        question = input("请输入问题: ")
        if question.lower() == 'quit':
            break
        
        answer, start_idx, end_idx = predict_single_question(model, tokenizer, question, context, device)
        print(f"\n预测答案: {answer}")
        print(f"答案位置: [{start_idx}, {end_idx}]")

# --- 6. 主函数 ---
def main():
    # 配置
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"使用设备: {device}")
    
    # 模型路径
    model_path = "/home/xh/yxh/XianYu/Robeta1118/roberta_squad1.1_finetuned"  # 训练好的模型路径
    squad_dev_path = "/home/xh/yxh/squad_data_v2/validation-v1.1.json"  # 预测数据路径
    
    # 加载训练好的模型和分词器
    print("加载模型和分词器...")
    tokenizer = RobertaTokenizerFast.from_pretrained(model_path)
    model = RobertaForQuestionAnswering.from_pretrained(model_path)
    
    # 创建预测数据集
    print("创建预测数据集...")
    predict_dataset = SquadDatasetForPrediction(tokenizer, squad_dev_path)
    print(f"预测数据数量: {len(predict_dataset)}")
    
    # 进行预测
    print("开始预测...")
    predictions, nbest_predictions = predict(model, tokenizer, predict_dataset, device)
    
    # 评估模型性能
    print("\n=== 模型评估结果 ===")
    metrics = evaluate_squad_metrics(predictions, predict_dataset)
    
    print(f"\n评估统计:")
    print(f"总问题数: {metrics['total_questions']}")
    print(f"已评估问题数: {metrics['evaluated_questions']}")
    
    print(f"\nSQuAD评估指标:")
    print(f"Exact Match (EM): {metrics['exact_match']:.2f}%")
    print(f"F1 Score: {metrics['f1']:.2f}%")
    
    # 保存预测结果
    print("\n保存预测结果...")
    
    # 保存最佳答案预测
    with open("final_predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    
    # 保存top-n答案（包含概率）
    with open("nbest_predictions.json", "w", encoding="utf-8") as f:
        nbest_output = {}
        for qid, answers in nbest_predictions.items():
            nbest_output[qid] = answers
        json.dump(nbest_output, f, indent=2, ensure_ascii=False)
    
    # 保存评估结果
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print("预测结果已保存到 final_predictions.json 和 nbest_predictions.json")
    print("评估结果已保存到 evaluation_results.json")
    
    # 打印一些预测样例和评估对比
    print("\n=== 预测样例与评估 ===")
    sample_count = 0
    for qid, pred_answer in predictions.items():
        if sample_count >= 5:  # 只显示5个样例
            break
            
        # 找到对应的真实答案
        true_answers = []
        context = ""
        question = ""
        for example in predict_dataset.examples:
            if example["id"] == qid:
                true_answers = [ans["text"] for ans in example["answers"]]
                context = example["context"]
                question = example["question"]
                break
        
        if true_answers:
            print(f"\n样例 {sample_count + 1}:")
            print(f"  ID: {qid}")
            print(f"  问题: {question}")
            print(f"  上下文: {context[:100]}...")
            print(f"  真实答案: {true_answers[0]}")
            print(f"  预测答案: {pred_answer}")
            
            # 计算这个样例的分数
            em = exact_match_score(pred_answer, true_answers[0])
            f1 = f1_score(pred_answer, true_answers[0])
            print(f"  样例分数 - EM: {'✓' if em else '✗'}, F1: {f1:.3f}")
            
            # 显示top-3候选答案
            if qid in nbest_predictions and len(nbest_predictions[qid]) > 1:
                print("  其他候选答案:")
                for j, candidate in enumerate(nbest_predictions[qid][:3]):
                    print(f"    {j+1}. {candidate['text']} (得分: {candidate['probability']:.2f})")
            print("-" * 80)
            sample_count += 1

if __name__ == "__main__":
    # 批量预测整个数据集
    main()

    # 交互预测
    # interactive_predict()
