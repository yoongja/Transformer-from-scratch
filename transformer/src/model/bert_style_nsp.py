import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from transformers import AutoTokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


from src.transformer_scratch import Encoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache_dir = 'YOUR'
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", cache_dir=cache_dir)
vocab_size = tokenizer.vocab_size
pad_token_id = tokenizer.pad_token_id

block_size = 128

# NSP용 문장쌍 데이터셋 구성
def make_sentence_pairs(dataset, tokenizer, block_size):
    texts = [line for line in dataset["text"] if len(line.strip()) > 0]
    pairs = []
    for i in range(len(texts) - 1):
        sent_a = texts[i]
        # 50프로 구성
        if random.random() < 0.5:
            sent_b = texts[i + 1]
            is_next = 1
        else:
            sent_b = random.choice(texts)
            is_next = 0
        encoded = tokenizer(sent_a, sent_b, truncation=True, padding="max_length",
                            max_length=block_size, return_tensors="pt")
        pairs.append({
            "input_ids": encoded["input_ids"].squeeze(0),
            "token_type_ids": encoded["token_type_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "is_next": torch.tensor(is_next)
        })
    return pairs

# Collate function
def collate_fn(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    token_type_ids = torch.stack([item["token_type_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    is_next = torch.stack([item["is_next"] for item in batch])
    return {
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
        "is_next": is_next
    }

# MLM 마스킹 함수
def mask_tokens(inputs, tokenizer, mlm_probability=0.15):
    labels = inputs.clone()
    probability_matrix = torch.full(labels.shape, mlm_probability, device=inputs.device)
    special_tokens_mask = [
        tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
    ]
    special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool, device=inputs.device)
    probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[~masked_indices] = -100

    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=inputs.device)).bool() & masked_indices
    inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=inputs.device)).bool() & masked_indices & ~indices_replaced
    random_words = torch.randint(low=0, high=tokenizer.vocab_size, size=labels.shape, device=inputs.device)
    inputs[indices_random] = random_words[indices_random]

    return inputs, labels

# 모델 설정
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

class BertForPretraining(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.mlm_head = nn.Linear(config.d_hidn, config.n_enc_vocab)
        self.nsp_head = nn.Linear(config.d_hidn, 2)

    def forward(self, input_ids, token_type_ids):
        outputs, _ = self.encoder(input_ids)
        # outputs, _ = self.encoder(input_ids, token_type_ids)
        # cls만 뽑아옴
        cls_output = outputs[:, 0, :]
        mlm_logits = self.mlm_head(outputs)
        nsp_logits = self.nsp_head(cls_output)
        return mlm_logits, nsp_logits

def compute_pretraining_loss(mlm_logits, mlm_labels, nsp_logits, nsp_labels):
    mlm_loss = F.cross_entropy(mlm_logits.view(-1, mlm_logits.size(-1)), mlm_labels.view(-1), ignore_index=-100)
    nsp_loss = F.cross_entropy(nsp_logits, nsp_labels)
    return mlm_loss + nsp_loss

# 데이터 로딩
raw_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
pairs = make_sentence_pairs(raw_dataset, tokenizer, block_size)
dataloader = DataLoader(pairs, batch_size=16, shuffle=True, collate_fn=collate_fn)

# 학습
model = BertForPretraining(config).to(device)
optimizer = optim.AdamW(model.parameters(), lr=3e-4)

for epoch in range(3):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        nsp_labels = batch["is_next"].to(device)

        masked_inputs, mlm_labels = mask_tokens(input_ids, tokenizer)
        masked_inputs = masked_inputs.to(device)
        mlm_labels = mlm_labels.to(device)

        mlm_logits, nsp_logits = model(masked_inputs, token_type_ids)
        loss = compute_pretraining_loss(mlm_logits, mlm_labels, nsp_logits, nsp_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"[Epoch {epoch}] Loss: {total_loss / len(dataloader):.4f}")

torch.save(model.state_dict(), "/data4/yoonji/port_prediction/checkpoint/bert_with_nsp.pt")
print("모델 저장 완료: bert_with_nsp.pt")

# -------------------------------
# [MASK] 토큰 예측 함수 (MLM 테스트)
@torch.no_grad()
def predict_masked_tokens(model, tokenizer, text):
    model.eval()
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    token_type_ids = inputs["token_type_ids"]

    # mlm
    mlm_logits, _ = model(input_ids, token_type_ids)
    masked_indices = (input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)
    pred_ids = mlm_logits[masked_indices].argmax(-1)

    return tokenizer.decode(pred_ids)


# [MASK] 예측 테스트 실행
masked_sentence = "The capital of France is [MASK]."
predicted = predict_masked_tokens(model, tokenizer, masked_sentence)
print(f"MLM 예측 결과: {masked_sentence} → {predicted}")


# -------------------------------
# NSP 문장쌍 예측 함수
@torch.no_grad()
def predict_nsp(model, tokenizer, sent_a, sent_b):
    model.eval()
    encoded = tokenizer(sent_a, sent_b, return_tensors="pt", padding="max_length", truncation=True, max_length=128).to(device)
    input_ids = encoded["input_ids"]
    token_type_ids = encoded["token_type_ids"]

    # cls
    _, nsp_logits = model(input_ids, token_type_ids)
    probs = F.softmax(nsp_logits, dim=-1)
    pred = torch.argmax(probs, dim=-1).item()
    return pred, probs.squeeze().tolist()


# NSP 테스트 실행
sent_a = "The Eiffel Tower is in Paris."
sent_b1 = "It is one of the most famous landmarks in the world."  # 이어지는 문장
sent_b2 = "Dinosaurs lived millions of years ago."                # 랜덤 문장

label_map = ["NotNext", "IsNext"]
pred1, prob1 = predict_nsp(model, tokenizer, sent_a, sent_b1)
print(f"NSP 예측 (정상 문장): {label_map[pred1]} 확률={prob1}")

pred2, prob2 = predict_nsp(model, tokenizer, sent_a, sent_b2)
print(f"NSP 예측 (랜덤 문장): {label_map[pred2]} 확률={prob2}")

'''
MLM 예측 결과: The capital of France is [MASK]. → it
NSP 예측 (정상 문장): NotNext 확률=[0.5758963227272034, 0.424103707075119]
NSP 예측 (랜덤 문장): IsNext 확률=[0.4885370433330536, 0.511462926864624]
'''