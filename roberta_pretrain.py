from Robeta1118.roberta_core import *
from Robeta1118.transformer_encoder import *

# 主函数
def main():
    # 定义模型参数配置
    config = RoBERTaConfig(
        vocab_size=50265,  # RoBERTa vocabulary size
        embed_dim=768,     # Hidden size
        num_heads=12,      # Number of attention heads
        ff_dim=3072,       # Feed-forward dimension
        num_layers=12,     # Number of transformer layers
        max_len=514,       # Maximum sequence length
        dropout=0.1
    )

    # 创建模型
    model = RoBERTaForMaskedLM(config)
    
    # 定义模型训练参数 batch_size=2, seq_len=10 --- 按照论文中的配置，越大性能越好
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len))  # All tokens are valid
    
    # Forward pass
    outputs = model(input_ids, attention_mask=attention_mask)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output logits shape: {outputs['logits'].shape}")
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # 构建label训练
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels[input_ids == 1] = -100  # Mask padding tokens in loss calculation
    
    outputs_with_loss = model(input_ids, attention_mask=attention_mask, labels=labels)
    print(f"Loss: {outputs_with_loss['loss']}")

if __name__ == "__main__":
    main()