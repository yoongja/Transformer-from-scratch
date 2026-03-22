# /data4/yoonji/port_prediction/src/inference/multifeature_inference_2.py

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.transformer_scratch import (MultiHeadAttention, PoswiseFeedForwardNet,
                                     attention_decoder_mask,
                                     attention_pad_mask,
                                     get_sinusoid_encoding_table)

DEFAULT_CKPT = "YOUR.pt"
DEFAULT_DATA = "YOUR/transformer/src/data/rossmann/train.csv"

# ----------------------------
# 0) 데이터 전처리 (학습 없이)
# ----------------------------
def load_and_prepare_data(data_path: str, window_size: int):
    # 혼합 dtype 경고 방지를 위해 StateHoliday는 문자열로 고정
    df = pd.read_csv(data_path, parse_dates=["Date"], dtype={"StateHoliday": "string"})
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # 각 Store 시계열 끝에 EOS 행 1개 추가
    groups = []
    for store_id, group in df.groupby("Store", sort=False):
        group = group.sort_values("Date").copy()
        eos_row = group.iloc[-1].copy()
        eos_row["Date"] = eos_row["Date"] + pd.Timedelta(days=1)
        eos_row["EOS"] = 1
        eos_row["Sales"] = 0
        eos_row["Open"] = 1
        eos_row["Promo"] = 0
        eos_row["StateHoliday"] = "0"
        eos_row["SchoolHoliday"] = 0
        group["EOS"] = 0
        groups.append(pd.concat([group, eos_row.to_frame().T], ignore_index=True))

    df = pd.concat(groups, ignore_index=True)
    df = df[["Store", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday", "Date", "EOS"]]

    # 범주형 인덱스: StateHoliday -> index
    state_vals = sorted(df["StateHoliday"].astype(str).unique().tolist())
    state2idx = {s: i for i, s in enumerate(state_vals)}
    df["StateHoliday_idx"] = df["StateHoliday"].astype(str).map(state2idx).astype(int)

    # 스토어별 Sales z-score (정규화 통계도 함께 반환)
    store_mean, store_std = {}, {}
    def z_per_store(group: pd.DataFrame):
        real_sales = group[group["EOS"] == 0]["Sales"].astype(float)
        m = real_sales.mean()
        s = real_sales.std(ddof=0) or 1.0
        g2 = group.copy()
        g2["Sales_norm"] = (g2["Sales"].astype(float) - m) / s
        return g2, float(m), float(s)

    normd = []
    for sid, g in df.groupby("Store", sort=False):
        g2, m, s = z_per_store(g)
        normd.append(g2)
        store_mean[int(sid)] = m
        store_std[int(sid)] = s
    df = pd.concat(normd, ignore_index=True)

    # 카테고리 설정 (훈련과 동일)
    categorical_columns = ["Store", "Open", "Promo", "StateHoliday_idx", "SchoolHoliday", "EOS"]
    vocab_sizes = [
        int(df["Store"].max()) + 1,  # Store
        2,                           # Open
        2,                           # Promo
        len(state2idx),              # StateHoliday_idx
        2,                           # SchoolHoliday
        2,                           # EOS
    ]

    return df, state2idx, vocab_sizes, store_mean, store_std, categorical_columns


# ----------------------------
# 1) 모델 구성 (훈련과 동일)
# ----------------------------
class Config:
    def __init__(self, cat_vocab_sizes, cat_emb_dims, cont_emb_dim, n_dec_seq,
                 num_head=4, ff_dim=256, dropout=0.1, layer_norm_epsilon=1e-5, n_layer=4, i_pad=-1):
        self.cat_vocab_sizes = cat_vocab_sizes
        self.cat_emb_dims = cat_emb_dims
        self.cont_emb_dim = cont_emb_dim
        self.n_dec_seq = n_dec_seq

        self.d_hidn = cont_emb_dim + sum(cat_emb_dims)
        self.hidden_dim = self.d_hidn

        self.num_head = num_head
        self.n_head = num_head
        self.head_dim = self.d_hidn // num_head
        self.d_head = self.head_dim

        self.ff_dim = ff_dim
        self.dropout = dropout
        self.layer_norm_epsilon = layer_norm_epsilon
        self.n_layer = n_layer
        self.i_pad = i_pad  # pad 토큰 없음 → -1 사용

class MultiFeatureEmbedding(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.category_embeddings = nn.ModuleList([
            nn.Embedding(v, d) for v, d in zip(config.cat_vocab_sizes, config.cat_emb_dims)
        ])
        self.continuous_projector = nn.Linear(1, config.cont_emb_dim)
        sinusoid = torch.tensor(get_sinusoid_encoding_table(config.n_dec_seq + 1, config.d_hidn), dtype=torch.float)
        self.position_embedding = nn.Embedding.from_pretrained(sinusoid, freeze=True)
        self.config = config

    def forward(self, categorical_inputs, continuous_inputs):
        # categorical_inputs: list of 6 tensors (B, T)
        # continuous_inputs: (B, T, 1) — Sales_norm
        cat_emb_list = [emb(x) for emb, x in zip(self.category_embeddings, categorical_inputs)]
        cont_emb = self.continuous_projector(continuous_inputs)
        x = torch.cat([cont_emb] + cat_emb_list, dim=-1)  # (B, T, d_hidn)
        batch_size, seq_len, _ = x.size()
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len) + 1
        return x + self.position_embedding(positions)

class GPTDecoderLayer(nn.Module):
    def __init__(self, config: Config):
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

class Decoder(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.embedding = MultiFeatureEmbedding(config)
        self.blocks = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layer)])
        self.config = config

    def forward(self, categorical_inputs, continuous_inputs):
        x = self.embedding(categorical_inputs, continuous_inputs)
        reference_ids = categorical_inputs[-1]  # EOS 스트림과 shape 동일
        pad_mask = attention_pad_mask(reference_ids, reference_ids, self.config.i_pad)
        dec_mask = attention_decoder_mask(reference_ids)
        mask = (pad_mask + dec_mask) > 0
        for block in self.blocks:
            x = block(x, mask)
        return x  # (B, T, d_hidn)

class SingleHeadMultiOutput(nn.Module):
    """
    단일 Linear로 6개 타깃을 한 번에 출력:
      - Sales_norm: 회귀 1차원
      - Open: 2 클래스
      - Promo: 2 클래스
      - StateHoliday_idx: state_vocab_size 클래스
      - SchoolHoliday: 2 클래스
      - EOS: 2 클래스
    """
    def __init__(self, config: Config, state_vocab_size: int):
        super().__init__()
        self.decoder = Decoder(config)
        self.fc = nn.Linear(config.d_hidn, 1 + 2 + 2 + state_vocab_size + 2 + 2)
        self.state_vocab_size = state_vocab_size

    def forward(self, categorical_inputs, continuous_inputs):
        h = self.decoder(categorical_inputs, continuous_inputs)  # (B, T, d)
        last = h[:, -1, :]                                      # (B, d)
        logits = self.fc(last)                                  # (B, total)
        s0 = 1
        s1 = s0 + 2
        s2 = s1 + 2
        s3 = s2 + self.state_vocab_size
        s4 = s3 + 2
        s5 = s4 + 2
        sales = logits[:, :1].squeeze(-1)              # (B,)
        open_logit = logits[:, s0:s1]                  # (B,2)
        promo_logit = logits[:, s1:s2]                 # (B,2)
        state_logit = logits[:, s2:s3]                 # (B,state_vocab)
        school_logit = logits[:, s3:s4]                # (B,2)
        eos_logit = logits[:, s4:s5]                   # (B,2)
        return sales, open_logit, promo_logit, state_logit, school_logit, eos_logit

# ----------------------------
# 2) 체크포인트 로드
# ----------------------------
def load_model_from_ckpt(ckpt_path: str, vocab_sizes, window_size: int, state_vocab_size: int, device: torch.device):
    # 체크포인트에 config dict가 들어있으면 그대로 사용, 없으면 합리적인 기본값 사용
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_cfg = ckpt.get("config", None)

    if ckpt_cfg is not None:
        config = Config(
            cat_vocab_sizes=vocab_sizes,
            cat_emb_dims=ckpt_cfg.get("cat_emb_dims", [32, 4, 4, 4, 4, 4]),
            cont_emb_dim=ckpt_cfg.get("cont_emb_dim", 32),
            n_dec_seq=window_size,
            num_head=ckpt_cfg.get("num_head", 4),
            ff_dim=ckpt_cfg.get("ff_dim", 256),
            dropout=ckpt_cfg.get("dropout", 0.1),
            layer_norm_epsilon=ckpt_cfg.get("layer_norm_epsilon", 1e-5),
            n_layer=ckpt_cfg.get("n_layer", 4),
            i_pad=ckpt_cfg.get("i_pad", -1),
        )
    else:
        # 훈련 코드 기본값과 동일
        config = Config(
            cat_vocab_sizes=vocab_sizes,
            cat_emb_dims=[32, 4, 4, 4, 4, 4],
            cont_emb_dim=32,
            n_dec_seq=window_size,
            num_head=4, ff_dim=256, dropout=0.1, layer_norm_epsilon=1e-5, n_layer=4, i_pad=-1
        )

    model = SingleHeadMultiOutput(config, state_vocab_size=state_vocab_size).to(device)
    state = ckpt["model"] if "model" in ckpt else ckpt  # 혹시 바로 state_dict가 저장된 경우 대비
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, config

# ----------------------------
# 3) 한 스토어의 초기 윈도우 만들기
# ----------------------------
def make_initial_window(df: pd.DataFrame, store_id: int, window_size: int, state2idx: dict):
    g = df[df["Store"] == store_id].sort_values("Date").reset_index(drop=True)
    if len(g) < window_size:
        raise ValueError(f"Store {store_id}: not enough history for window={window_size} (got {len(g)})")

    # 마지막 WINDOW 구간
    win = g.iloc[len(g) - window_size : len(g)]
    # 카테고리 6개
    cats = [
        torch.tensor(win["Store"].values.astype(np.int64)).unsqueeze(0),           # (1,T)
        torch.tensor(win["Open"].values.astype(np.int64)).unsqueeze(0),
        torch.tensor(win["Promo"].values.astype(np.int64)).unsqueeze(0),
        torch.tensor(win["StateHoliday_idx"].values.astype(np.int64)).unsqueeze(0),
        torch.tensor(win["SchoolHoliday"].values.astype(np.int64)).unsqueeze(0),
        torch.tensor(win["EOS"].values.astype(np.int64)).unsqueeze(0),
    ]
    # 연속형 Sales_norm
    cont = torch.tensor(win["Sales_norm"].values.astype(np.float32)).view(1, -1, 1)  # (1,T,1)
    return cats, cont

# ----------------------------
# 4) Recursive 예측 (EOS 나오면 종료)
# ----------------------------
@torch.no_grad()
def recursive_forecast(
    model: SingleHeadMultiOutput,
    init_cats,            # list[Tensor]: 6 x (1,T)
    init_sales,           # Tensor: (1,T,1)
    horizon: int,
    device: torch.device,
    store_id: int,
    store_mean: dict,
    store_std: dict,
    denorm: bool = True
):
    CAT_KEYS = ["Store", "Open", "Promo", "StateHoliday_idx", "SchoolHoliday", "EOS"]

    cats = [x.clone().to(device) for x in init_cats]
    sales = init_sales.clone().to(device)

    all_preds = {
        "sales_norm": [],
        "open": [],
        "promo": [],
        "state_idx": [],
        "school": [],
        "eos": [],
    }

    for t in range(horizon):
        y_sales, y_open, y_promo, y_state, y_school, y_eos = model(cats, sales)

        # 저장 (norm)
        all_preds["sales_norm"].append(float(y_sales.item()))
        all_preds["open"].append(int(y_open.argmax(dim=-1).item()))
        all_preds["promo"].append(int(y_promo.argmax(dim=-1).item()))
        all_preds["state_idx"].append(int(y_state.argmax(dim=-1).item()))
        all_preds["school"].append(int(y_school.argmax(dim=-1).item()))
        eos_pred = int(y_eos.argmax(dim=-1).item())
        all_preds["eos"].append(eos_pred)

        # EOS 예측 시 즉시 종료
        if eos_pred == 1:
            break

        # 슬라이딩 업데이트
        # 1) 연속형
        sales = torch.cat([sales[:, 1:, :], y_sales.view(1, 1, 1)], dim=1)
        # 2) 범주형
        new_cats = []
        next_cat_tokens = [
            cats[0][:, -1:],                               # Store은 보통 고정 (동일 Store에서 예측)
            torch.tensor([[all_preds["open"][-1]]], device=device, dtype=torch.long),
            torch.tensor([[all_preds["promo"][-1]]], device=device, dtype=torch.long),
            torch.tensor([[all_preds["state_idx"][-1]]], device=device, dtype=torch.long),
            torch.tensor([[all_preds["school"][-1]]], device=device, dtype=torch.long),
            torch.tensor([[eos_pred]], device=device, dtype=torch.long),
        ]
        for i, c in enumerate(cats):
            nxt = next_cat_tokens[i]
            new_cats.append(torch.cat([c[:, 1:], nxt], dim=1))
        cats = new_cats

    # 역정규화된 Sales
    if denorm:
        m = float(store_mean[int(store_id)])
        s = float(store_std[int(store_id)])
        sales_denorm = (np.array(all_preds["sales_norm"], dtype=np.float32) * s + m).tolist()
    else:
        sales_denorm = None

    return all_preds, sales_denorm


# ----------------------------
# 5) CLI 진입점
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Inference-only script for multi-feature decoder.")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT, help="Path to checkpoint .pt")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA, help="Path to rossmann train.csv")
    parser.add_argument("--store_id", type=int, default=1, help="Store ID to forecast")
    parser.add_argument("--window", type=int, default=48, help="Decoder input window size")
    parser.add_argument("--horizon", type=int, default=14, help="Max recursive steps")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    parser.add_argument("--no_denorm", action="store_true", help="Do not denormalize Sales")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")

    # 데이터 준비 (학습 없이)
    df, state2idx, vocab_sizes, store_mean, store_std, categorical_columns = load_and_prepare_data(
        data_path=args.data, window_size=args.window
    )

    # 모델 로드
    model, config = load_model_from_ckpt(
        ckpt_path=args.ckpt,
        vocab_sizes=vocab_sizes,
        window_size=args.window,
        state_vocab_size=len(state2idx),
        device=device
    )

    # 초기 윈도우 구성
    init_cats, init_sales = make_initial_window(df, args.store_id, args.window, state2idx)

    # 예측
    preds, sales_denorm = recursive_forecast(
        model=model,
        init_cats=init_cats,
        init_sales=init_sales,
        horizon=args.horizon,
        device=device,
        store_id=args.store_id,
        store_mean=store_mean,
        store_std=store_std,
        denorm=not args.no_denorm
    )

    # 출력
    print(f"\n[Store {args.store_id}] Recursive forecast up to {args.horizon} steps")
    print("- Sales_norm:", preds["sales_norm"])
    if sales_denorm is not None:
        print("- Sales (denorm):", sales_denorm)
    print("- Open:", preds["open"])
    print("- Promo:", preds["promo"])
    print("- StateHoliday_idx:", preds["state_idx"])
    print("- SchoolHoliday:", preds["school"])
    print("- EOS:", preds["eos"])
    print()

if __name__ == "__main__":
    main()