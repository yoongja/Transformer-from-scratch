import torch
import numpy as np
import os
import sys
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.transformer_scratch import (
    MultiHeadAttention, PoswiseFeedForwardNet,
    attention_pad_mask, attention_decoder_mask,
    get_sinusoid_encoding_table
)
from src.model.multifeature_forecast import DecoderOnlyWeatherTransformer, Config 

# 경로 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_path = "/data4/yoonji/port_prediction/checkpoint/gpt_weather_model.pt"
data_path = "/data4/yoonji/port_prediction/src/data/mpi_roof.csv"

# feature 설정
features = ['T (degC)', 'rh (%)', 'p (mbar)']
n_bins = 64

# CSV 로드 및 전처리
correct_headers = [
    "Date Time", "p (mbar)", "T (degC)", "Tpot (K)", "Tdew (degC)", "rh (%)",
    "VPmax (mbar)", "VPact (mbar)", "VPdef (mbar)", "sh (g/kg)", "H2OC (mmol/mol)",
    "rho (g/m**3)", "wv (m/s)", "max. wv (m/s)", "wd (deg)", "rain (mm)", "raining (s)",
    "SWDR (W/m²)", "PAR (µmol/m²/s)", "max. PAR (µmol/m²/s)", "Tlog (degC)", "CO2 (ppm)"
]
df = pd.read_csv(data_path, delimiter=',', encoding='latin1')
df.columns = correct_headers
df = df.dropna().reset_index(drop=True)

# KBinsDiscretizer로 이산화
discretizers = {}
for f in features:
    discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
    df[f + "_idx"] = discretizer.fit_transform(df[[f]]).astype(int)
    discretizers[f] = discretizer

# 하나의 샘플 시퀀스 추출
window_size = 48
idx_cols = [f + "_idx" for f in features]
sample = df[idx_cols].iloc[0:window_size].values.T  # (3, 48)
sample_tensors = [torch.LongTensor(x).unsqueeze(0).to(device) for x in sample]  # 각 (1, 48)

# 모델 로드
config = Config()
model = DecoderOnlyWeatherTransformer(config).to(device)
model.load_state_dict(torch.load(save_path))
model.eval()
print("모델 불러오기 완료")

# 다중 시점 예측 함수
def multi_step_forecast(model, input_features, horizon, discretizers, device):
    preds = []
    current_inputs = [f.clone() for f in input_features]  # (1, T)

    for _ in range(horizon):
        with torch.no_grad():
            pred = model(current_inputs)        # (1, 3)
        preds.append(pred.squeeze(0).cpu().numpy())

        next_inputs = []
        for i, f_name in enumerate(features):
            val = pred[0, i].item()
            bin_idx = discretizers[f_name].transform([[val]]).astype(int)[0][0] # 모델이 예측한 실수 값(val) 을 이산화(discretization)하여 bin index(bin_idx)로 바꿈
            '''
            현재 시퀀스에서 가장 오래된 값을 버리고 ([:, 1:])
            새로운 bin index ([[bin_idx]])를 붙여 한 스텝 밀어낸 새로운 시퀀스 구성
            shape은 그대로 유지 (1, T)
            '''
            new_seq = torch.cat(
                [current_inputs[i][:, 1:], torch.tensor([[bin_idx]], device=device)], dim=1
            )
            next_inputs.append(new_seq)
        current_inputs = next_inputs

    return np.array(preds)  # (H, 3)

# 실행
horizon = 5
preds = multi_step_forecast(model, sample_tensors, horizon, discretizers, device)

# 출력
print(f"\n다중 시점 예측값 (T, rh, p):")
for i, step in enumerate(preds):
    print(f"Step {i+1}: T={step[0]:.2f}, RH={step[1]:.2f}, P={step[2]:.2f}")