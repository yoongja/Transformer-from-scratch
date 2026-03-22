import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.transformer_scratch  import (MultiHeadAttention, PoswiseFeedForwardNet,
                   attention_decoder_mask, attention_pad_mask,
                   get_sinusoid_encoding_table)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
vocab_size = tokenizer.vocab_size

'''
모든 forward 메서드는 모델에 데이터가 전달될 때 호출되어 실제 계산 과정을 담당
init 에서 설정한 레이어와 연산을 사용해 입력 데이터를 출력 데이터로 변환
따라서, forward는 모델의 실행 부분을 정의, 모델 객체가 함수처럼 호출될 때 자동으로 실행
'''

'''
# Masked Multi-Head Attention은 토큰 시퀀스의 Self Attention 과정에서 
# 현재 토큰의 시점보다 미래 시점의 토큰들은 마스킹을 하여 미래 시점의 토큰을 예측하도록 학습을 수행하기 위한 구조
	1.	Masked Self-Attention
	2.	Residual + LayerNorm (x2)
	3.	Position-wise FeedForward Network (FFN)
'''

class GPTDecoderLayer(nn.Module):
    def __init__(self, config):
        # 부모 클래스 인잇 호출
        super().__init__()
        self.self_attention = MultiHeadAttention(config)
        # layernorm -> 미니배치 통계기반 정규화 기법과 다르게, 각 층 내의 활성화 함수를 통과하는 모든 특성에 대해 정규화를 진행
        # 이를 통해 배치 크기에 의존하지 않고, 각 샘플 내에서 독립적으로 작동
        self.layer_norm1 = nn.LayerNorm(config.d_hidn, eps=config.layer_norm_epsilon)
        # “이 토큰이 문장 내에서 몇 번째에 있는가?“를 알려주는 벡터
        self.pos_ffn = PoswiseFeedForwardNet(config)
        self.layer_norm2 = nn.LayerNorm(config.d_hidn, eps=config.layer_norm_epsilon)

    def forward(self, x, self_attention_mask):
        attn_output, _ = self.self_attention(x, x, x, self_attention_mask)
        x = self.layer_norm1(x + attn_output)
        ffn_output = self.pos_ffn(x)
        x = self.layer_norm2(x + ffn_output)
        # 입력시퀀스 전체의 임베딩 벡터 , # shape은 (batch_size, seq_len, hidden_dim)
        return x

class Decoder(nn.Module):  # GPT-style decoder
    def __init__(self, config):
        super().__init__()
        # 정수 토큰 → 학습 가능한 벡터로 변환
        # num_embeddings, embedding_dim <임베딩을 할 단어의 총 수 // vocabsize-1까지의 값을 가질 수 있음, 모든 인덱스 값 범위내에 있어야만함, 각 단어를 표현할 벡터의 차원>
        self.embedding = nn.Embedding(config.n_dec_vocab, config.d_hidn)
        # 위치 정보를 표현하는 사인/코사인 기반 positional encoding table을 생성 / n_dec_seq + 1은 문장 길이 + 패딩을 고려한 길이
        sinusoid_table = torch.FloatTensor(get_sinusoid_encoding_table(config.n_dec_seq + 1, config.d_hidn))
        # 위에서 만든 위치 임베딩 테이블을 학습하지 않고 고정된 임베딩으로 등록
        self.pos_embedding = nn.Embedding.from_pretrained(sinusoid_table, freeze=True)
        # Transformer의 디코더 레이어 스택을 만들어냄, n_layer => 깊이 6
        self.layers = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layer)])

    def forward(self, input_ids, enc_inputs=None, enc_outputs=None):
        positions = torch.arange(input_ids.size(1), device=input_ids.device).expand_as(input_ids) + 1
        positions.masked_fill_(input_ids.eq(0), 0)  # pad = 0
        # 토큰 임베딩과 더해서 위치 정보를 입력에 주입
        x = self.embedding(input_ids) + self.pos_embedding(positions)

        # 입력 시퀀스에서 padding 토큰(input_ids == 0)에 대해 attention 하지 말라고 막는 마스크
        attention_pad = attention_pad_mask(input_ids, input_ids, i_pad=0)
        # attention_decoder_mask — Causal 마스크 / 자기 자신 이후의 위치에는 attention 하지 못하도록 막기
        # 즉, autoregressive decoding을 위한 triangular mask
        # pad 마스크와 causal 마스크를 더해서, 두 조건을 동시에 만족해야만 attention 가능
        attention_mask = torch.gt(attention_pad + attention_decoder_mask(input_ids), 0)

        for layer in self.layers:
            # x: 초기에는 임베딩 + 포지션 임베딩이 적용된 입력. 이후에는 각 layer를 통과하면서 점점 더 깊은 표현을 학습한 hidden representation이 됨
            x = layer(x, attention_mask)
        return x, None, None

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = Decoder(config)
        # lm_head의 역할은 Transformer의 마지막 출력(hidden states)을 실제 예측값인 토큰 확률 분포로 바꿔주는 것
        # GPT 디코더에서 나온 hidden vector(예: 768차원)를, **단어 집합의 크기만큼(logits)**으로 변환해주는 마지막 층
        self.lm_head = nn.Linear(config.d_hidn, config.n_dec_vocab, bias=False)

    def forward(self, input_ids):
        dec_outputs, _, _ = self.decoder(input_ids=input_ids, enc_inputs=None, enc_outputs=None)
        # 입력 차원: d_hidn (예: 768)
        # •	출력 차원: n_dec_vocab (예: vocab size, 50,000)
        # logits.shape = (batch_size, seq_len, vocab_size)
        # •	즉, 각 시점의 hidden state → 각 단어의 로짓 (logits = softmax 전 점수)으로 변환
        logits = self.lm_head(dec_outputs)
        return logits

'''
•	첫 번째 인자 "wikitext": 데이터셋 이름
•	두 번째 인자 "wikitext-2-raw-v1": 해당 데이터셋의 구성(subset)
'''

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
# breakpoint()
print(dataset["train"][3])

block_size = 128  # 시퀀스 길이
'''
huggingface dataset.map에 들어갈 전처리 함수
'''
def tokenize_and_group(example):
    '''
    •	example["text"]가 문자열 리스트일 때, tokenizer로 토큰화하여 input_ids만 가져옴.
	•	attention_mask 안 쓰고, 자르지도 않음(truncation=False).
    {
        'input_ids': tensor([[....]]),
        'attention_mask': tensor([[....]])
    }
    '''
    input_ids = tokenizer(example["text"], return_attention_mask=False, truncation=False)["input_ids"]
    
    # 모든 문장을 flatten 후 block_size 단위로 자름
    '''
    •	여러 문장을 이어붙여 하나의 긴 토큰 리스트로 만듦.
	•	예: [[1,2,3],[4,5]] → [1,2,3,4,5]
    '''
    all_tokens = []
    for tokens in input_ids:
        all_tokens.extend(tokens)
    # 뒷부분 잘라서 128의 배수만 유지 (나머지는 버림). => 방식들..!  다른 방식으로는 나머지를 padding 하거나 다음 block으로 넘기기도  
    total_length = (len(all_tokens) // block_size) * block_size
    all_tokens = all_tokens[:total_length]
    # input_blocks = [all_tokens[i:i + block_size] for i in range(0, total_length, block_size)]
    input_blocks = [all_tokens[i:i + block_size] for i in range(0, total_length, block_size)]
    return {"input_ids": input_blocks}

'''
•	위 함수를 huggingface dataset["train"]에 적용해서 새로운 input_ids 생성.
•	원래 텍스트는 삭제 (remove_columns=["text"]).
'''
tokenized_dataset = dataset["train"].map(tokenize_and_group, batched=True, remove_columns=["text"])
# 토큰이 하나도 없는 샘플 제거
tokenized_dataset = tokenized_dataset.filter(lambda x: len(x["input_ids"]) > 0)
# 토큰이 하나도 없는 샘플 제거
tokenized_dataset.set_format(type="torch", columns=["input_ids"])

class Config:
    n_dec_vocab = vocab_size
    d_hidn = 512
    hidden_dim = d_hidn
    n_layer = 6
    num_head = 8 # Multi-head Attention에서 head 수
    n_head = num_head
    head_dim = 64 # attention head의 차원
    d_head = head_dim
    ff_dim = 2048 # Feed Forward Network 내부의 확장 차원
    dropout = 0.1 # 과적합(overfitting)을 막기 위해 학습 중 일부 뉴런을 임시로 꺼주는 비율
    layer_norm_epsilon = 1e-5 # LayerNorm 안정화를 위한 작은 상수
    n_dec_seq = block_size # 한 문장의 최대 길이 (=128)
    i_pad = tokenizer.pad_token_id

config = Config()
model = DecoderOnlyTransformer(config)
model = model.to("cuda")

import torch.optim as optim
from torch.utils.data import DataLoader

dataloader = DataLoader(tokenized_dataset, batch_size=16, shuffle=True)

optimizer = optim.AdamW(model.parameters(), lr=3e-4)

'''
contiguous 정의
view()는 메모리 연속성이 보장되어야만 작동
	•	x[:, :-1, :] 또는 x[:, 1:]처럼 슬라이싱한 텐서는 물리적으로 연속적이지 않을 수 있음
	•	그래서 .view() 하기 전에 .contiguous()로 메모리를 다시 정리해줘야 안전하게 reshape가 가능
즉, .contiguous()는 슬라이스된 텐서를 다시 정렬된 상태로 복사하는 것
'''


# 모델이 예측한 확률 분포(임베딩)와 실제 레이블 분포 간의 차이를 계산
def decoder_only_loss_fn(logits, input_ids, pad_token_id):
    # logits.shape = (batch_size, seq_len, vocab_size)
    # logits[b, t, v]는 b번째 문장의 t번째 위치에서 v번째 단어의 logit 점수
    shift_logits = logits[:, :-1, :].contiguous()
    # input_ids.shape = (batch_size, seq_len = Token)
    # contiguous() => 
    shift_labels = input_ids[:, 1:].contiguous()
    # view함수는 텐서의 모양을 변경하는 파이토치 메서드
    # F.cross_entropy(input, target)은 다음과 같은 입력을 받음
    # input  shape: (N, C)   # N = 전체 토큰 수, C = 클래스 수 (= vocab size)
    # target shape: (N,)     # 각 토큰의 정답 index
    return F.cross_entropy(
        shift_logits.view(-1, logits.size(-1)), 
        shift_labels.view(-1), 
        ignore_index=pad_token_id
        )

for epoch in range(20): # 에포크 
    model.train()
    total_loss = 0
    # DataLoader가 앞서 정의한 128토큰짜리 묶인 시퀀스들을 배치 처리(batch_size개)로 학습에 넣음
    for batch in dataloader:
        input_ids = batch["input_ids"].to("cuda")
        # torch.Size([16, 128, 50257])
        logits = model(input_ids)
        # config.i_pad = 50256
        loss = decoder_only_loss_fn(logits, input_ids, config.i_pad)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        # breakpoint()
    print(f"[Epoch {epoch}] loss: {total_loss / len(dataloader):.4f}")

# Save checkpoint
torch.save(model.state_dict(), "/data4/yoonji/port_prediction/gpt_decoder_checkpoint_v2.pt")
print("✅ 모델 저장 완료: gpt_decoder_checkpoint.pt")

# Inference after training
import torch


# 이 함수 안에서는 gradient를 계산하지 마!
# 즉, 추론(inference) 모드로 실행
@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_len=50):
    # 모델을 평가 모드로 전환 (dropout, batchnorm 등 끔)
    model.eval()
    # tokenizer의 Output은 dictionary 형태 {'input_ids', 'attention_mask'}
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")
    for _ in range(max_len):
        logits = model(input_ids)
        # logits.shape = (batch_size, seq_len, vocab_size)
        next_token_logits = logits[:, -1, :]
        # keepdim이 없으면 1차원이 됨
        next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token_id], dim=1)
        if next_token_id.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)

prompt = "Once upon a time"
generated = generate_text(model, tokenizer, prompt, max_len=50)
print("Generated:", generated)

prompt = "Yonsei University in"
generated = generate_text(model, tokenizer, prompt, max_len=50)
print("Generated:", generated)