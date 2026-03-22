import os, sys, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.transformer_scratch import (
    MultiHeadAttention, PoswiseFeedForwardNet,
    attention_pad_mask, attention_decoder_mask,
    get_sinusoid_encoding_table
)

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
DATA_PATH = "/data4/yoonji/port_prediction/src/data/rossmann/train_split.csv"
CKPT_DIR  = "/data4/yoonji/port_prediction/checkpoint"
os.makedirs(CKPT_DIR, exist_ok=True)

# ========== 0) 데이터 로드 & <EOS> 추가 ==========
df = pd.read_csv(DATA_PATH, parse_dates=["Date"], dtype={"StateHoliday": "string"}).sort_values(["Store","Date"]).reset_index(drop=True)

'''
         Store  DayOfWeek       Date  Sales  Customers  Open  Promo StateHoliday  SchoolHoliday
0            1          2 2013-01-01      0          0     0      0            a              1
1            1          3 2013-01-02   5530        668     1      0            0              1
2            1          4 2013-01-03   4327        578     1      0            0              1
3            1          5 2013-01-04   4486        619     1      0            0              1
4            1          6 2013-01-05   4997        635     1      0            0              1
...        ...        ...        ...    ...        ...   ...    ...          ...            ...
1017204   1115          1 2015-07-27  10712        608     1      1            0              1
1017205   1115          2 2015-07-28   8093        500     1      1            0              1
1017206   1115          3 2015-07-29   7661        473     1      1            0              1
1017207   1115          4 2015-07-30   8405        502     1      1            0              1
1017208   1115          5 2015-07-31   8680        538     1      1            0              1
'''
groups = []
df = df.sort_values(["Store", "Date"]).copy()
df["EOS"] = 0  # 초기화

# 각 Store별로 마지막 행의 EOS만 1로 설정
last_indices = df.groupby("Store", sort=False).tail(1).index
df.loc[last_indices, "EOS"] = 1

# 필요한 열만 선택
df = df[["Store", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday", "Date", "EOS"]]

# 테스트용 (일부만 잘라서 사용)
df = df.head(30000).reset_index(drop=True)
'''
(Pdb) df[df["Store"] == 1][["Store", "Date", "EOS"]].tail(10)
    Store                 Date EOS
933     1  2015-07-23 00:00:00   0
934     1  2015-07-24 00:00:00   0
935     1  2015-07-25 00:00:00   0
936     1  2015-07-26 00:00:00   0
937     1  2015-07-27 00:00:00   0
938     1  2015-07-28 00:00:00   0
939     1  2015-07-29 00:00:00   0
940     1  2015-07-30 00:00:00   0
941     1  2015-07-31 00:00:00   1


(Pdb) df[(df["Store"] == 1) & (df["EOS"] == 0)]
    Store Sales Open Promo StateHoliday SchoolHoliday                 Date EOS
0       1     0    0     0            a             1  2013-01-01 00:00:00   0
1       1  5530    1     0            0             1  2013-01-02 00:00:00   0
2       1  4327    1     0            0             1  2013-01-03 00:00:00   0
3       1  4486    1     0            0             1  2013-01-04 00:00:00   0
4       1  4997    1     0            0             1  2013-01-05 00:00:00   0
..    ...   ...  ...   ...          ...           ...                  ...  ..
937     1  6102    1     1            0             1  2015-07-27 00:00:00   0
938     1  5011    1     1            0             1  2015-07-28 00:00:00   0
939     1  4782    1     1            0             1  2015-07-29 00:00:00   0
940     1  5020    1     1            0             1  2015-07-30 00:00:00   0
941     1  5263    1     1            0             1  2015-07-31 00:00:00   1
[942 rows x 8 columns]
'''

# ===== A) 범주형 인코딩: StateHoliday → index ===== # "0", "a"
# 유니크 값을 모아 사전(state2idx)을 만들고, 인덱스로 치환해서 모델 입력용 정수 카테고리로 바꿔둠
state_vals = sorted(df["StateHoliday"].astype(str).unique().tolist())
state2idx = {s:i for i,s in enumerate(state_vals)}
df["StateHoliday_idx"] = df["StateHoliday"].astype(str).map(state2idx).astype(int)

# ===== B) 연속형 정규화: Sales(z-score, per store) =====
store_mean, store_std = {}, {}

def compute_zscore_per_store(group_dataframe: pd.DataFrame):
    real_sales = group_dataframe[group_dataframe["EOS"] == 0]["Sales"].astype(float)
    mean_value = real_sales.mean()
    std_value = real_sales.std(ddof=0) or 1.0  # 분산 0 방지

    group_dataframe = group_dataframe.copy()
    group_dataframe["Sales_norm"] = (group_dataframe["Sales"].astype(float) - mean_value) / std_value
    return group_dataframe, mean_value, std_value

normalized_group_list = []
for store_id, group_dataframe in df.groupby("Store", sort=False):
    normalized_group, mean_value, std_value = compute_zscore_per_store(group_dataframe)
    normalized_group_list.append(normalized_group)
    store_mean[int(store_id)] = float(mean_value)
    store_std[int(store_id)] = float(std_value)

df = pd.concat(normalized_group_list, ignore_index=True)

# ===== 2) 범주형 임베딩용 인덱스 =====
# Open은 0 또는 1만 있으니 2, StateHoliday_idx는 사전에 정의한 state2idx 길이만큼
categorical_columns = ["Store", "Open", "Promo", "StateHoliday_idx", "SchoolHoliday", "EOS"]
vocab_sizes = [
    int(df["Store"].max()) + 1,  # Store
    2,                           # Open
    2,                           # Promo
    len(state2idx),              # StateHoliday_idx  (위에서 쓰던 state2idx 그대로 사용 중이면 유지)
    2,                           # SchoolHoliday
    2,                           # EOS
]

# ===== 3) 시퀀스 생성 (모든 타깃 생성: Sales_norm + Open/Promo/State/School/EOS) =====
WINDOW_SIZE = 48
X_categorical, X_sales = [], []
Y_targets, Y_store_ids = [], []

'''
스토어별로 날짜 순으로 데이터를 정렬한 후, WINDOW_SIZE=48 길이의 슬라이딩 윈도우
48 시점의 입력 → 다음 시점(t+1)의 출력 구조
'''
for store_id, group_dataframe in df.groupby("Store", sort=False):
    group_dataframe = group_dataframe.sort_values("Date").reset_index(drop=True)
    for start_index in range(0, len(group_dataframe) - WINDOW_SIZE):
        target_row = group_dataframe.iloc[start_index + WINDOW_SIZE]
        window_frame = group_dataframe.iloc[start_index : start_index + WINDOW_SIZE]
        X_categorical.append([
            window_frame["Store"].values.astype(np.int64),
            window_frame["Open"].values.astype(np.int64),
            window_frame["Promo"].values.astype(np.int64),
            window_frame["StateHoliday_idx"].values.astype(np.int64),
            window_frame["SchoolHoliday"].values.astype(np.int64),
            window_frame["EOS"].values.astype(np.int64),
        ])
        X_sales.append(window_frame["Sales_norm"].values.astype(np.float32).reshape(-1, 1))
        # Unified target: [sales_norm, open, promo, state, school, eos]
        Y_targets.append(np.array([
            np.float32(target_row["Sales_norm"]),
            np.float32(target_row["Open"]),
            np.float32(target_row["Promo"]),
            np.float32(target_row["StateHoliday_idx"]),
            np.float32(target_row["SchoolHoliday"]),
            np.float32(target_row["EOS"])
        ], dtype=np.float32))
        Y_store_ids.append(int(store_id))

# ===== 4) 데이터셋 =====
class RossmannDataset(Dataset):
    def __init__(self, X_categorical, X_sales, y_targets, y_store_ids):
        self.X_categorical = X_categorical
        self.X_sales = X_sales
        self.y_targets = y_targets
        self.y_store_ids = y_store_ids # 따로 빼둠

    def __len__(self):
        return len(self.y_targets)

    def __getitem__(self, index):
        categorical_sequence = [torch.tensor(arr, dtype=torch.long) for arr in self.X_categorical[index]]  # 6*(T,)
        continuous_sequence  = torch.tensor(self.X_sales[index], dtype=torch.float)                         # (T,1)
        return (
            categorical_sequence,
            continuous_sequence,
            torch.tensor(self.y_targets[index], dtype=torch.float),     # (6,)
            torch.tensor(self.y_store_ids[index], dtype=torch.long)     # ()
        )

def collate_batch(batch):
    categorical_lists = list(zip(*[item[0] for item in batch]))                  # 6 lists
    categorical_batch = [torch.stack(tensors, dim=0) for tensors in categorical_lists]  # 6*(B,T)
    continuous_batch  = torch.stack([item[1] for item in batch], dim=0)          # (B,T,1)
    y_targets = torch.stack([item[2] for item in batch], dim=0)                  # (B,6)
    y_sid     = torch.stack([item[3] for item in batch], dim=0)                  # (B,)
    # Return targets as dict for compatibility, but only y_targets is used for loss
    targets = {
        "targets": y_targets,   # (B,6)
        "sid": y_sid,
    }
    return categorical_batch, continuous_batch, targets

dataloader = DataLoader(
    RossmannDataset(
        X_categorical, X_sales,
        Y_targets, Y_store_ids
    ),
    batch_size=64,
    shuffle=True,
    collate_fn=collate_batch,
)

#############################################
# Config
#############################################
class Config:
    cat_vocab_sizes = vocab_sizes
    cat_emb_dims = [32,4,4,4,4,4]   # Store,Open,Promo,State,School,EOS
    cont_emb_dim = 32
    n_dec_seq = WINDOW_SIZE
    d_hidn = cont_emb_dim + sum(cat_emb_dims)
    hidden_dim = d_hidn
    num_head = 4; n_head = num_head
    head_dim = d_hidn // num_head; d_head = head_dim
    ff_dim = 256; dropout = 0.1; layer_norm_epsilon = 1e-5
    n_layer = 4; i_pad = -1  # pad 없음


#############################################
# Embedding: Multi-feature input + Positional Encoding
#############################################
class MultiFeatureEmbedding(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.cat_embs = nn.ModuleList([nn.Embedding(v, d) for v, d in zip(config.cat_vocab_sizes, config.cat_emb_dims)])
        self.proj = nn.Linear(1, config.cont_emb_dim)
        sinusoid = torch.tensor(get_sinusoid_encoding_table(config.n_dec_seq + 1, config.d_hidn), dtype=torch.float)
        self.pos_emb = nn.Embedding.from_pretrained(sinusoid, freeze=True)
        self.config = config
    def forward(self, cats, cont):  # cats: 6*(B,T), cont: (B,T,1)
        cat_e = [emb(x) for emb,x in zip(self.cat_embs, cats)]
        x = torch.cat([self.proj(cont)] + cat_e, dim=-1)        # (B,T,d) # 연속형 + 모든 범주형 임베딩
        B,T,_ = x.size()
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B,T)+1 
        return x + self.pos_emb(pos) # 위치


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
        self.embedding = MultiFeatureEmbedding(config)
        self.layers = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layer)])
        self.config = config

    def forward(self, categorical_inputs, continuous_inputs):
        # categorical_inputs: list of 6 tensors, each (B, T)
        # continuous_inputs: (B, T, 1)
        x = self.embedding(categorical_inputs, continuous_inputs)  # (B, T, d_hidn)
        ref = categorical_inputs[-1]  # use EOS stream for mask shape
        pad_mask = attention_pad_mask(ref, ref, self.config.i_pad)
        dec_mask = attention_decoder_mask(ref)
        mask = (pad_mask + dec_mask) > 0
        for layer in self.layers:
            x = layer(x, mask)
        return x


#############################################
# DecoderOnlyTransformer for Weather Prediction
#############################################
class MultiHeadStoreTransformer(nn.Module):
    """
      - sales: regression (B,)
      - open/promo/school/eos: binary logits (B,)
      - state: multi-class logits (B, num_states)
    """
    def __init__(self, config, num_states: int):
        super().__init__()
        self.decoder = Decoder(config)
        self.sales_head  = nn.Linear(config.d_hidn, 1)            # regression
        self.open_head   = nn.Linear(config.d_hidn, 1)            # binary logit
        self.promo_head  = nn.Linear(config.d_hidn, 1)            # binary logit
        self.state_head  = nn.Linear(config.d_hidn, num_states)   # multi-class logits
        self.school_head = nn.Linear(config.d_hidn, 1)            # binary logit
        self.eos_head    = nn.Linear(config.d_hidn, 1)            # binary logit

    def forward(self, categorical_inputs, continuous_inputs):
        hidden = self.decoder(categorical_inputs, continuous_inputs)   # (B,T,d)
        last_hidden = hidden[:, -1, :]                                 # (B,d)
        # 피처별 헤드 6개로 나눠서 dict로 냄
        return {
            "sales":  self.sales_head(last_hidden).squeeze(-1),        # (B,)
            "open":   self.open_head(last_hidden).squeeze(-1),         # (B,)
            "promo":  self.promo_head(last_hidden).squeeze(-1),        # (B,)
            "state":  self.state_head(last_hidden),                    # (B,num_states)
            "school": self.school_head(last_hidden).squeeze(-1),       # (B,)
            "eos":    self.eos_head(last_hidden).squeeze(-1),          # (B,)
        }
#############################################
# Loss
#############################################
def multi_task_loss(outputs, targets):
    """
    Type-grouped losses using feature-specific heads.
    outputs: dict from model forward
    targets["targets"]: (B,6) = [sales_norm, open, promo, state_idx, school, eos]
    """
    y = targets["targets"]
    y_sales  = y[:, 0].float()
    y_open   = y[:, 1].float()
    y_promo  = y[:, 2].float()
    y_state  = y[:, 3].long()
    y_school = y[:, 4].float()
    y_eos    = y[:, 5].float()

    # (1) Regression
    loss_sales  = F.mse_loss(outputs["sales"], y_sales)

    # (2) Binary classification (BCE with logits)
    loss_open   = F.binary_cross_entropy_with_logits(outputs["open"],   y_open)
    loss_promo  = F.binary_cross_entropy_with_logits(outputs["promo"],  y_promo)
    loss_school = F.binary_cross_entropy_with_logits(outputs["school"], y_school)
    loss_eos    = F.binary_cross_entropy_with_logits(outputs["eos"],    y_eos)

    # (3) Multi-class classification
    loss_state  = F.cross_entropy(outputs["state"], y_state)

    total = loss_sales + loss_open + loss_promo + loss_state + loss_school + loss_eos
    parts = {
        "sales":  loss_sales.item(),
        "open":   loss_open.item(),
        "promo":  loss_promo.item(),
        "state":  loss_state.item(),
        "school": loss_school.item(),
        "eos":    loss_eos.item(),
    }
    return total, parts

#############################################
# train
#############################################
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = Config()
    model = MultiHeadStoreTransformer(config, num_states=len(state2idx)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    n_epochs = 20

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in dataloader:
            categorical_inputs, continuous_inputs, targets = batch
            categorical_inputs = [c.to(device) for c in categorical_inputs]
            continuous_inputs  = continuous_inputs.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}

            outputs = model(categorical_inputs, continuous_inputs)
            loss, parts = multi_task_loss(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = targets["targets"].size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_loss = total_loss / max(1, total_samples)
        print(f"[Epoch {epoch+1}] Loss: {avg_loss:.4f}")

    # 최종 모델 저장
    torch.save(
        {"model": model.state_dict(), "config": config.__dict__},
        os.path.join(CKPT_DIR, "multifeature_decoder_final_v2.pt")
    )
    return model, config, device

#############################################
# forecast
#############################################
@torch.no_grad()
def recursive_forecast(
    model,
    init_categorical,      # list[Tensor] 6 x (1, T)
    init_sales,            # Tensor (1, T, 1) — 정규화된 Sales 시퀀스
    max_steps,             # 최대 생성 스텝
    device="cpu",
    denorm=False,
    store_id=None,
    store_mean=None,
    store_std=None,
):
    # 입력 복사
    categorical_seq = [x.clone().to(device) for x in init_categorical]  # 6*(1,T)
    sales_seq       = init_sales.clone().to(device)                      # (1,T,1)

    steps = []
    for _ in range(max_steps):
        outputs = model(categorical_seq, sales_seq)
        sales_norm = outputs["sales"].view(1)  # (1,)

        # binary logits -> prob -> threshold 0.5
        open_prob   = torch.sigmoid(outputs["open"].view(1))
        promo_prob  = torch.sigmoid(outputs["promo"].view(1))
        school_prob = torch.sigmoid(outputs["school"].view(1))
        eos_prob    = torch.sigmoid(outputs["eos"].view(1))

        next_sales_norm = sales_norm.view(1,1,1)  # (1,1,1)
        sales_seq = torch.cat([sales_seq[:, 1:, :], next_sales_norm], dim=1)

        next_open   = (open_prob   >= 0.5).long().view(1,1)
        next_promo  = (promo_prob  >= 0.5).long().view(1,1)
        next_school = (school_prob >= 0.5).long().view(1,1)
        next_eos    = (eos_prob    >= 0.5).long().view(1,1)

        # state: argmax over logits
        state_logits = outputs["state"].view(1, -1)  # (1,num_states)
        next_state_idx = torch.argmax(state_logits, dim=-1).long().view(1,1)

        # 3) 슬라이딩(카테고리 순서 고정: ["Store","Open","Promo","StateHoliday_idx","SchoolHoliday","EOS"])
        new_cats = []
        # Store는 고정(마지막 값 유지)
        new_cats.append(torch.cat([categorical_seq[0][:, 1:], categorical_seq[0][:, -1:]], dim=1))
        new_cats.append(torch.cat([categorical_seq[1][:, 1:], next_open],   dim=1))
        new_cats.append(torch.cat([categorical_seq[2][:, 1:], next_promo],  dim=1))
        new_cats.append(torch.cat([categorical_seq[3][:, 1:], next_state_idx],  dim=1))
        new_cats.append(torch.cat([categorical_seq[4][:, 1:], next_school], dim=1))
        new_cats.append(torch.cat([categorical_seq[5][:, 1:], next_eos],    dim=1))
        categorical_seq = new_cats

        step_out = {
            "sales_norm": float(sales_norm.item()),
            "open":   int(next_open.item()),
            "promo":  int(next_promo.item()),
            "state":  int(next_state_idx.item()),
            "school": int(next_school.item()),
            "eos":    int(next_eos.item()),
        }
        if denorm and (store_id is not None):
            mean_value = float(store_mean[int(store_id)])
            std_value  = float(store_std[int(store_id)])
            step_out["sales"] = step_out["sales_norm"] * std_value + mean_value

        steps.append(step_out)
        if step_out["eos"] == 1:
            break
    return steps

if __name__ == "__main__":
    model, config, device = train()
    model.eval()

    # 한 배치 샘플로 시연
    batch = next(iter(dataloader))
    categorical_batch, continuous_batch, targets = batch

    init_categorical = [x[:1].to(device) for x in categorical_batch]  # 6*(1,T)
    init_sales       = continuous_batch[:1].to(device)                # (1,T,1)
    store_id_value   = int(targets["sid"][:1].item())

    generations = recursive_forecast(
        model,
        init_categorical,
        init_sales,
        max_steps=4,
        device=device,
        denorm=True,
        store_id=store_id_value,
        store_mean=store_mean,
        store_std=store_std,
    )

    print("Generated steps:")
    for i, step in enumerate(generations, 1):
        print(i, step)

'''
[Epoch 1] Loss: 1.4847
[Epoch 2] Loss: 0.7005
[Epoch 3] Loss: 0.5463
[Epoch 4] Loss: 0.4330
[Epoch 5] Loss: 0.3630
[Epoch 6] Loss: 0.3283
[Epoch 7] Loss: 0.2947
[Epoch 8] Loss: 0.2829
[Epoch 9] Loss: 0.2564
[Epoch 10] Loss: 0.2500
[Epoch 11] Loss: 0.2340
[Epoch 12] Loss: 0.2321
[Epoch 13] Loss: 0.2131
[Epoch 14] Loss: 0.2027
[Epoch 15] Loss: 0.1957
[Epoch 16] Loss: 0.1881
[Epoch 17] Loss: 0.1868
[Epoch 18] Loss: 0.1726
[Epoch 19] Loss: 0.1744
[Epoch 20] Loss: 0.1604
Generated steps:
1 {'sales_norm': 0.11834518611431122, 'open': 1, 'promo': 0, 'state': 0, 'school': 0, 'eos': 0, 'sales': 4902.7762621999955}
2 {'sales_norm': -1.9689478874206543, 'open': 0, 'promo': 0, 'state': 0, 'school': 0, 'eos': 0, 'sales': 122.22652319850931}
3 {'sales_norm': 1.1295573711395264, 'open': 1, 'promo': 1, 'state': 0, 'school': 0, 'eos': 0, 'sales': 7218.766387635745}
4 {'sales_norm': 0.6348751187324524, 'open': 1, 'promo': 1, 'state': 0, 'school': 0, 'eos': 0, 'sales': 6085.790313208269}
'''