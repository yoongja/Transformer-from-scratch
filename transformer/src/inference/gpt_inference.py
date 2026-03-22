import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from model import (MultiHeadAttention, PoswiseFeedForwardNet,
                   attention_decoder_mask, attention_pad_mask,
                   get_sinusoid_encoding_table)

from transformers import AutoTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
vocab_size = tokenizer.vocab_size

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
    n_dec_seq = 128 # 한 문장의 최대 길이 (=128)
    i_pad = tokenizer.pad_token_id


class GPTDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attention = MultiHeadAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.d_hidn, eps=config.layer_norm_epsilon)
        self.pos_ffn = PoswiseFeedForwardNet(config)
        self.layer_norm2 = nn.LayerNorm(config.d_hidn, eps=config.layer_norm_epsilon)

    def forward(self, x, self_attention_mask):
        attn_output, _ = self.self_attention(x, x, x, self_attention_mask)
        x = self.layer_norm1(x + attn_output)
        ffn_output = self.pos_ffn(x)
        x = self.layer_norm2(x + ffn_output)
        return x

class Decoder(nn.Module):  # GPT-style decoder
    def __init__(self, config):
        super().__init__()
        self.embedding = nn.Embedding(config.n_dec_vocab, config.d_hidn)
        sinusoid_table = torch.FloatTensor(get_sinusoid_encoding_table(config.n_dec_seq + 1, config.d_hidn))
        self.pos_embedding = nn.Embedding.from_pretrained(sinusoid_table, freeze=True)
        self.layers = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layer)])

    def forward(self, input_ids, enc_inputs=None, enc_outputs=None):
        positions = torch.arange(input_ids.size(1), device=input_ids.device).expand_as(input_ids) + 1
        positions.masked_fill_(input_ids.eq(0), 0)  # pad = 0
        x = self.embedding(input_ids) + self.pos_embedding(positions)

        attention_pad = attention_pad_mask(input_ids, input_ids, i_pad=0)
        attention_mask = torch.gt(attention_pad + attention_decoder_mask(input_ids), 0)

        for layer in self.layers:
            x = layer(x, attention_mask)
        return x, None, None

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = Decoder(config)
        self.lm_head = nn.Linear(config.d_hidn, config.n_dec_vocab, bias=False)

    def forward(self, input_ids):
        dec_outputs, _, _ = self.decoder(input_ids=input_ids, enc_inputs=None, enc_outputs=None)
        logits = self.lm_head(dec_outputs)
        return logits

config = Config()
model = DecoderOnlyTransformer(config)


ckpt_path = "YOUR.pt"
model.load_state_dict(torch.load(ckpt_path))
model = model.to("cuda")
model.eval()

@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_len=50):
    model.eval()
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")

    for _ in range(max_len):
        logits = model(input_ids)
        next_token_logits = logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token_id], dim=1)
        if next_token_id.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)

prompt = "Senjō"
generated = generate_text(model, tokenizer, prompt, max_len=50)
print("Generated:", generated)
# total_params = sum(p.numel() for p in model.parameters())
# print(f"Total parameters: {total_params:,}")