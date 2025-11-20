import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    RobertaTokenizerFast,
    RobertaForQuestionAnswering,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
import json
from tqdm.auto import tqdm

"""
微调 RoBERTa 模型用于 SQuAD 1.1 任务
"""

# --- 1. 自定义 Dataset 类 ---
class SquadDataset(Dataset):
    def __init__(self, tokenizer, file_path, max_length=512):
        """
        Args:
            tokenizer: HuggingFace tokenizer
            file_path: Path to the SQuAD JSON file
            max_length: Maximum sequence length for the model
        """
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
                    is_impossible = qa.get("is_impossible", False)
                    answers = qa.get("answers", [])
                    # SQuAD 1.1 有答案，所以 is_impossible 总是 False--答案列表通常只有一个，取第一个
                    if answers:
                        answer_text = answers[0]["text"]
                        answer_start = answers[0]["answer_start"]
                        answer_end = answer_start + len(answer_text) - 1
                    else:
                        # 避免 SQuAD 1.1 有无答案的情况
                        answer_text = ""
                        answer_start = -1
                        answer_end = -1

                    examples.append({
                        "id": qid,
                        "question": question,
                        "context": context,
                        "answer_text": answer_text,
                        "answer_start": answer_start,
                        "answer_end": answer_end
                    })
        return examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        question = example["question"]
        context = example["context"]
        answer_start = example["answer_start"]
        answer_end = example["answer_end"]

        # 使用 tokenizer 编码 question 和 context
        tokenized = self.tokenizer(
            question,
            context,
            truncation=True,  # 改为 True，这样无论长短都会处理
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
            return_offsets_mapping=True,
            # stride=128,  # 超长文本截断时的滑动窗口步长
            return_overflowing_tokens=False,
        )

        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        offset_mapping = tokenized["offset_mapping"].squeeze(0)

        # 将字符级别的 start/end 位置转换为 token 级别
        start_position = 0
        end_position = 0
        
        if answer_start >= 0 and answer_end >= 0:
            # 找到答案起始 token 的索引
            start_found = False
            end_found = False
            
            for i, (start, end) in enumerate(offset_mapping):
                if start <= answer_start < end:
                    start_position = i
                    start_found = True
                if start <= answer_end < end:
                    end_position = i
                    end_found = True
                    
            # 如果没找到合适的token位置，设置为0
            if not start_found:
                start_position = 0
            if not end_found:
                end_position = 0
                
            # 确保结束位置不小于开始位置
            if end_position < start_position:
                end_position = start_position

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "start_positions": torch.tensor(start_position, dtype=torch.long),
            "end_positions": torch.tensor(end_position, dtype=torch.long),
            "id": example["id"],
            "context": context,
            "answer_text": example["answer_text"],
            "offset_mapping": offset_mapping,
        }

# --- 2. 微调函数 ---
def train_model(model, tokenizer, train_dataset, eval_dataset, device, epochs=3, batch_size=16, lr=3e-5, warmup_steps=0):
    """
    微调 RoBERTa 模型用于 SQuAD 任务
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    model.to(device)
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in progress_bar:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_positions = batch["start_positions"].to(device)
            end_positions = batch["end_positions"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                start_positions=start_positions,
                end_positions=end_positions,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

        avg_train_loss = total_loss / len(train_loader) 
        print(f"Average training loss for epoch {epoch+1}: {avg_train_loss:.4f}")

        # 计算平均损失
        model.eval()
        total_eval_loss = 0
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_positions = batch["start_positions"].to(device)
            end_positions = batch["end_positions"].to(device)

            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions,
                )
                eval_loss = outputs.loss
                total_eval_loss += eval_loss.item()

        avg_eval_loss = total_eval_loss / len(eval_loader)
        print(f"Average validation loss for epoch {epoch+1}: {avg_eval_loss:.4f}")
        model.train()

    # 保存微调后的模型
    model.save_pretrained("./roberta_squad1.1_finetuned")
    tokenizer.save_pretrained("./roberta_squad1.1_finetuned")
    print("Model saved to ./roberta_squad1.1_finetuned")

# --- 3. 主函数 ---
def main():
    # --- 配置 ---
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model_name = "/home/xh/.cache/modelscope/hub/models/AI-ModelScope/roberta-base" # 训练好的roberta模型路径
    squad_train_path = "/home/xh/yxh/squad_data_v2/train-v1.1.json" # SQuAD 1.1 训练文件路径
    squad_dev_path = "/home/xh/yxh/squad_data_v2/validation-v1.1.json"   # SQuAD 1.1 验证文件路径

    # --- 加载模型和分词器 ---
    # 使用快速tokenizer
    tokenizer = RobertaTokenizerFast.from_pretrained(model_name)
    model = RobertaForQuestionAnswering.from_pretrained(model_name)

    # --- 创建数据集 ---
    train_dataset = SquadDataset(tokenizer, squad_train_path)
    eval_dataset = SquadDataset(tokenizer, squad_dev_path)

    # --- 微调模型 ---
    print("Starting fine-tuning...")
    train_model(model, tokenizer, train_dataset, eval_dataset, device, epochs=3, batch_size=8, lr=3e-5)
    print("Fine-tuning finished.")

if __name__ == "__main__":
    main()