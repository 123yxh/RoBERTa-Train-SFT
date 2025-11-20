import torch
import torch.nn as nn
from XianYu.Robeta1118.transformer_encoder import TransformerBlock

# 4. RoBERTa Embedding Layer 构建
class RoBERTaEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_len, pad_token_id=1, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_len, embed_dim)
        # self.type_embedding = nn.Embedding(2, embed_dim)  # RoBERTa doesn't use NSP
        
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, token_type_ids=None):
        seq_len = input_ids.size(1)
        
        # Token embeddings
        token_embeds = self.token_embedding(input_ids)
        
        # Position embeddings
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        position_embeds = self.position_embedding(position_ids).unsqueeze(0)  # (1, L, E)
        
        # NSP token type embeddings (not used in RoBERTa)------直接省略NSP
        # if token_type_ids is None:
        #     token_type_ids = torch.zeros_like(input_ids)
        # type_embeds = self.type_embedding(token_type_ids)
        
        # Combine embeddings
        # embeddings = token_embeds + position_embeds + type_embeds
        embeddings = token_embeds + position_embeds
        
        # Layer norm and dropout
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings

# 5. RoBERTa Model 构建
class RoBERTaModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = RoBERTaEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.embed_dim,
            max_len=config.max_len,
            pad_token_id=config.pad_token_id,
            dropout=config.dropout
        )
        
        self.encoder = nn.ModuleList([
            TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                ff_dim=config.ff_dim,
                dropout=config.dropout
            )
            for _ in range(config.num_layers)
        ])
        
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        # Embedding layer
        x = self.embeddings(input_ids, token_type_ids)
        
        # Apply attention mask: convert to float mask (1 for real tokens, 0 for padding)
        if attention_mask is not None:
            attention_mask = attention_mask.to(torch.float32)
        
        # Transformer layers
        for layer in self.encoder:
            x = layer(x, attention_mask)
        
        return x

# 6. RoBERTa for Masked Language Modeling (MLM)----掩码任务建模
class RoBERTaForMaskedLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.roberta = RoBERTaModel(config)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        
        # Tie weights between embedding and output projection
        self.lm_head.weight = self.roberta.embeddings.token_embedding.weight

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        # Forward through RoBERTa
        sequence_output = self.roberta(input_ids, attention_mask, token_type_ids)
        
        # Get predictions
        prediction_scores = self.lm_head(sequence_output)
        
        loss = None
        if labels is not None:
            # Only compute loss if labels are provided
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': prediction_scores
        }
    
# 7. Configuration Class
class RoBERTaConfig:
    def __init__(self,
                 vocab_size=50265,  # RoBERTa vocab size
                 embed_dim=768,
                 num_heads=12,
                 ff_dim=3072,
                 num_layers=12,
                 max_len=514,  # RoBERTa uses 514 (512 + 2 for <s> and </s>)
                 dropout=0.1,
                 pad_token_id=1,
                ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.max_len = max_len
        self.dropout = dropout
        self.pad_token_id = pad_token_id