import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from torch.utils.data import DataLoader

from transformers import AutoTokenizer

# 상위 디렉토리 등록 및 디바이스 설정
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# 경로 생성
os.makedirs("YOUR", exist_ok=True)
from src.transformer_scratch import Encoder

# 설정
cache_dir = '/data3/hg_weight/hg_weight'
device = "cuda" if torch.cuda.is_available() else "cpu"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", cache_dir=cache_dir)
pad_token_id = tokenizer.pad_token_id
vocab_size = tokenizer.vocab_size
block_size = 128

# 새로운 데이터셋 로드 (bookcorpusopen)
# 103MB
dataset = load_dataset("wikitext","wikitext-103-v1")

# 전처리 함수
def tokenize_and_group(example):
    input_ids = tokenizer(example["text"], return_attention_mask=False, truncation=False)["input_ids"]
    all_tokens = []
    for tokens in input_ids:
        all_tokens.extend(tokens)
    total_length = (len(all_tokens) // block_size) * block_size
    all_tokens = all_tokens[:total_length]
    input_blocks = [all_tokens[i:i + block_size] for i in range(0, total_length, block_size)]
    return {"input_ids": input_blocks}

# 데이터셋 전처리
tokenized_dataset = dataset["train"].map(tokenize_and_group, batched=True, remove_columns=["text"])
tokenized_dataset = tokenized_dataset.filter(lambda x: len(x["input_ids"]) > 0)
tokenized_dataset.set_format(type="torch", columns=["input_ids"])
dataloader = DataLoader(tokenized_dataset, batch_size=16, shuffle=True)

# Config
class Config:
    n_enc_vocab = vocab_size
    d_hidn = 512
    hidden_dim = d_hidn
    n_layer = 6
    num_head = 8
    n_head = num_head
    head_dim = 64
    d_head = head_dim
    ff_dim = 2048
    dropout = 0.1
    layer_norm_epsilon = 1e-5
    n_enc_seq = block_size
    i_pad = pad_token_id

config = Config()

# 모델 정의
class BertForMaskedLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.mlm_head = nn.Linear(config.d_hidn, config.n_enc_vocab, bias=False)

    def forward(self, input_ids):
        outputs, _ = self.encoder(input_ids)
        logits = self.mlm_head(outputs)
        return logits

model = BertForMaskedLM(config).to(device)

# 이전 체크포인트 불러오기
checkpoint_path = "/data4/yoonji/port_prediction/checkpoint/bert_encoder_checkpoint_v2.pt"
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print("기존 체크포인트 로드 완료")

optimizer = optim.AdamW(model.parameters(), lr=3e-4)

# Loss 함수
def masked_lm_loss_fn(logits, labels):
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)

# 마스킹 함수
def mask_tokens(inputs, tokenizer, mlm_probability=0.15):
    labels = inputs.clone()
    probability_matrix = torch.full(labels.shape, mlm_probability, device=inputs.device)
    special_tokens_mask = torch.tensor([
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
    ], dtype=torch.bool, device=inputs.device)
    probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100

    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=inputs.device)).bool() & masked_indices
    inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=inputs.device)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(low=0, high=tokenizer.vocab_size, size=labels.shape, device=inputs.device)
    inputs[indices_random] = random_words[indices_random]

    return inputs, labels

# 추가 학습 루프
for epoch in range(5):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        masked_inputs, labels = mask_tokens(input_ids, tokenizer)
        masked_inputs, labels = masked_inputs.to(device), labels.to(device)

        logits = model(masked_inputs)
        loss = masked_lm_loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"[Fine-tune Epoch {epoch}] loss: {total_loss / len(dataloader):.4f}")

# 저장
torch.save(model.state_dict(), "/data4/yoonji/port_prediction/checkpoint/bert_encoder_checkpoint_v3.pt")
print("fine-tuning 완료: bert_encoder_checkpoint_finetuned.pt")

'''
기존 체크포인트 로드 완료
[Fine-tune Epoch 0] loss: 3.9165
[Fine-tune Epoch 1] loss: 3.3711
[Fine-tune Epoch 2] loss: 3.1954
[Fine-tune Epoch 3] loss: 3.0681
[Fine-tune Epoch 4] loss: 2.9853
fine-tuning 완료: bert_encoder_checkpoint_finetuned.pt
'''