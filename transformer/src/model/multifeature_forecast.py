import pandas as pd
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.nn.functional import mse_loss
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.transformer_scratch import (
    MultiHeadAttention, PoswiseFeedForwardNet,
    attention_pad_mask, attention_decoder_mask,
    get_sinusoid_encoding_table
)
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
correct_headers = [
    "Date Time", "p (mbar)", "T (degC)", "Tpot (K)", "Tdew (degC)", "rh (%)",
    "VPmax (mbar)", "VPact (mbar)", "VPdef (mbar)", "sh (g/kg)", "H2OC (mmol/mol)",
    "rho (g/m**3)", "wv (m/s)", "max. wv (m/s)", "wd (deg)", "rain (mm)", "raining (s)",
    "SWDR (W/m²)", "PAR (µmol/m²/s)", "max. PAR (µmol/m²/s)", "Tlog (degC)", "CO2 (ppm)"
]
# Load CSV

df = pd.read_csv("/data4/yoonji/port_prediction/src/data/mpi_roof.csv", delimiter=',', encoding='latin1', header=0)
df.columns = correct_headers
# Drop NA and reset
df = df.dropna().reset_index(drop=True)

# 선택한 주요 feature (3개) 정의, 기온, 습도, 기압
features = ['T (degC)', 'rh (%)', 'p (mbar)']
n_bins = 64


'''
입력 시퀀스 X (48시점)             예측할 값 Y (t+1 시점)
─────────────────────────────    ─────────────────────
T₀  T₁  ... T₄₇                  →   T₄₈
RH₀ RH₁ ... RH₄₇                 →   RH₄₈
P₀  P₁  ... P₄₇                  →   P₄₈
'''

# 연속값 → 범주 index로 변환 (KBinsDiscretizer)
discretizers = {} # 각 feature 별로 객체 저장
for f in features:
    discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform') # 각 feature 64개 구간
    df[f + "_idx"] = discretizer.fit_transform(df[[f]]).astype(int) # feature 이산화 하여 정수 인덱스로 변환
    discretizers[f] = discretizer # feature이름을 key로 discretizer객체 저장

# Sequence 생성
window_size = 48  # 입력 시퀀스 길이
horizon = 1       # 예측 시점
X_seqs, Y_seqs = [], []
input_idx_features = [f + "_idx" for f in features]

for i in range(len(df) - window_size - horizon): # 30394
    x = df[input_idx_features].iloc[i:i+window_size].values.T   # (3, window_size)
    y = df[features].iloc[i+window_size].values # 원래 연속형 (t+1) 시점              # (3,)
    X_seqs.append(x)
    Y_seqs.append(y)

X_array = np.stack(X_seqs)  # (N, 3, T)
Y_array = np.stack(Y_seqs)  # (N, 3) , 샘플수 피처수
# breakpoint()
#PyTorch Dataset
class WeatherSequenceDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.LongTensor(X)  # 입력: index tensor
        self.Y = torch.FloatTensor(Y) # 출력: 연속값 예측

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return [self.X[idx, i] for i in range(self.X.shape[1])], self.Y[idx]

dataset = WeatherSequenceDataset(X_array, Y_array)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


#############################################
# Config
#############################################
class Config:
    feature_dims = [64, 64, 64]         # 이산화된 feature bins
    feature_emb_dim = 32
    n_feature = len(feature_dims)
    d_hidn = feature_emb_dim * n_feature  # = 96
    hidden_dim = d_hidn
    output_dims = [1, 1, 1]             # T, rh, p
    n_layer = 4
    num_head = 4
    n_head = num_head
    head_dim = d_hidn // num_head
    d_head = head_dim
    ff_dim = 256
    dropout = 0.1
    layer_norm_epsilon = 1e-5
    n_dec_seq = 48
    i_pad = 0

#############################################
# Embedding: Multi-feature categorical input + Positional Encoding
#############################################
class MultiFeatureEmbedding(nn.Module):
    def __init__(self, feature_dims, feature_emb_dim, seq_len, total_d_hidn):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(dim, feature_emb_dim) for dim in feature_dims
        ])
        sinusoid = get_sinusoid_encoding_table(seq_len + 1, total_d_hidn)
        sinusoid = torch.tensor(sinusoid, dtype=torch.float)
        self.pos_emb = nn.Embedding.from_pretrained(sinusoid, freeze=True)

    def forward(self, input_features):  # list of (B, T)
        embedded = [emb(f) for emb, f in zip(self.embeddings, input_features)]
        concat_emb = torch.cat(embedded, dim=-1)  # (B, T, d_hidn) -> B,T,96
        positions = torch.arange(concat_emb.size(1), device=concat_emb.device).expand_as(input_features[0]) + 1
        concat_emb += self.pos_emb(positions)
        return concat_emb

#############################################
# Transformer Decoder Layer
#############################################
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

#############################################
# Decoder = Embedding + N layer Decoder Blocks
#############################################
class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = MultiFeatureEmbedding(
            config.feature_dims, config.feature_emb_dim,
            config.n_dec_seq, config.d_hidn
        )
        self.layers = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layer)])
        self.config = config

    def forward(self, input_features):
        x = self.embedding(input_features)
        input_ids = input_features[0]  # mask 기준
        pad_mask = attention_pad_mask(input_ids, input_ids, self.config.i_pad)
        dec_mask = attention_decoder_mask(input_ids)
        mask = (pad_mask + dec_mask) > 0
        for layer in self.layers:
            x = layer(x, mask)
        return x

#############################################
# DecoderOnlyTransformer for Weather Prediction
#############################################
class DecoderOnlyWeatherTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = Decoder(config)
        self.heads = nn.ModuleList([
            nn.Linear(config.d_hidn, 1) for _ in range(3)
        ])

    def forward(self, input_features):  # list of 3 tensors (B, T)
        x = self.decoder(input_features)       # (B, T, d_hidn)
        # breakpoint()
        last = x[:, -1, :]                     # 마지막 시점만, # last는 각 시계열 샘플에 대해 마지막 시점에서의 통합 feature 표현
        outs = [head(last) for head in self.heads] # torch.Size([32, 96]) # 각 target(온도, 습도, 압력)을 예측하는 3개의 head에 전달되어 각각 (B, 1)
        return torch.cat(outs, dim=-1)         # (B, 3)

#############################################
# MSE Loss
#############################################
def multi_head_loss_fn(preds, targets): # 회귀
    return F.mse_loss(preds, targets, reduction='mean')


#############################################
# train
#############################################
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = Config()
    model = DecoderOnlyWeatherTransformer(config).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4)
    n_epochs = 20

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0

        for batch in dataloader:
            input_features = [b.to(device) for b in batch[0]]
            targets = batch[1].to(device)

            preds = model(input_features)
            loss = mse_loss(preds, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"[Epoch {epoch+1}] Loss: {avg_loss:.4f}")

    save_path = "/data4/yoonji/port_prediction/checkpoint/gpt_weather_model.pt"
    torch.save(model.state_dict(), save_path)
    print(f"모델 저장 완료: {save_path}")
    #############################################
    # forecast
    #############################################
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            input_features = [b.to(device) for b in batch[0]]
            targets = batch[1].to(device)
            preds = model(input_features)
            print("예측값:", preds[0])
            print("실제값:", targets[0])
            break