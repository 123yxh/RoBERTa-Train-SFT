from modelscope import snapshot_download
model_dir = snapshot_download('AI-ModelScope/roberta-base')

print(model_dir)