import torch
import torch.nn as nn
from transformers import AutoTokenizer
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.transformer_scratch import Encoder
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# GPU 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# Config 클래스 정의
class Config:
    n_enc_vocab = 30522  # bert-base-uncased vocab size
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
    n_enc_seq = 128
    i_pad = 0  # default pad token id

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

# 모델 생성 및 weight 로드
model = BertForMaskedLM(config).to(device)
ckpt_path = "/data4/yoonji/port_prediction/checkpoint/bert_encoder_checkpoint_v3.pt"
model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

# tokenizer 불러오기
# cache_dir = '/data3/hg_weight/hg_weight'
# tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", cache_dir=cache_dir)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
# 예측 함수
@torch.no_grad()
def predict_masked_token(model, tokenizer, text):
    model.eval()
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    logits = model(input_ids)
    masked_index = (input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)
    pred_ids = logits[masked_index].argmax(-1)
    if pred_ids.numel() == 1:
        return tokenizer.decode([pred_ids.item()])
    else:
        return tokenizer.decode(pred_ids.tolist())

# 여러 예시 문장에 대해 예측
masked_sentences = [
    "The capital [MASK] France is [MASK].",
    "The [MASK] of the United States is [MASK].",
    "He loves to eat [MASK] in the morning.",
    "The weather in [MASK] is usually [MASK] during winter.",
    "[MASK] is the largest planet in our solar system.",
    "She [MASK] to the store to buy [MASK].",
    "The [MASK] wrote a new [MASK] last week.",
    "My favorite programming language is [MASK].",
    "He [MASK] his homework before dinner.",
    "The [MASK] barked at the [MASK]."
]

for sentence in masked_sentences:
    print(f"입력 문장: {sentence}")
    print("예측 결과:", predict_masked_token(model, tokenizer, sentence))
    print("=" * 50)

'''
입력 문장: The capital [MASK] France is [MASK].
예측 결과: of unknown
==================================================
입력 문장: The [MASK] of the United States is [MASK].
예측 결과: formation unknown
==================================================
입력 문장: He loves to eat [MASK] in the morning.
예측 결과: him
==================================================
입력 문장: The weather in [MASK] is usually [MASK] during winter.
예측 결과: europe seen
==================================================
입력 문장: [MASK] is the largest planet in our solar system.
예측 결과: it
==================================================
입력 문장: She [MASK] to the store to buy [MASK].
예측 결과: returned her
==================================================
입력 문장: The [MASK] wrote a new [MASK] last week.
예측 결과: film and
==================================================
입력 문장: My favorite programming language is [MASK].
예측 결과: rare
==================================================
입력 문장: He [MASK] his homework before dinner.
예측 결과: and
==================================================
입력 문장: The [MASK] barked at the [MASK].
예측 결과: blue time
==================================================
'''


'''
입력 문장: The capital [MASK] France is [MASK].
예측 결과: of no
==================================================
입력 문장: The [MASK] of the United States is [MASK].
예측 결과: origin unknown
==================================================
입력 문장: He loves to eat [MASK] in the morning.
예측 결과: him
==================================================
입력 문장: The weather in [MASK] is usually [MASK] during winter.
예측 결과: winter seen
==================================================
입력 문장: [MASK] is the largest planet in our solar system.
예측 결과: jupiter
==================================================
입력 문장: She [MASK] to the store to buy [MASK].
예측 결과: traveled her
==================================================
입력 문장: The [MASK] wrote a new [MASK] last week.
예측 결과: show season
==================================================
입력 문장: My favorite programming language is [MASK].
예측 결과: .
==================================================
입력 문장: He [MASK] his homework before dinner.
예측 결과: demanded
==================================================
입력 문장: The [MASK] barked at the [MASK].
예측 결과: final end
==================================================
'''