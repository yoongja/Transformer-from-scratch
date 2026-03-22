import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "YOUR"

# 1. Load data
df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

# 2. EOS 설정 (Store별 마지막 행에 EOS = 1)
df["EOS"] = 0
last_indices = df.groupby("Store", sort=False).tail(1).index
df.loc[last_indices, "EOS"] = 1

# 3. Store ID를 80:20으로 split
store_ids = df["Store"].unique()
train_stores, val_stores = train_test_split(store_ids, test_size=0.2, random_state=42)

# 4. Store ID 기준으로 데이터 분할
train_df = df[df["Store"].isin(train_stores)].reset_index(drop=True)
val_df = df[df["Store"].isin(val_stores)].reset_index(drop=True)

# 5. Save
train_df.to_csv("YOUR/transformer/src/data/rossmann/train_split.csv", index=False)
val_df.to_csv("YOUR/transformer/src/data/rossmann/val_split.csv", index=False)

print(f"Train stores: {len(train_stores)}")
print(f"Val stores:   {len(val_stores)}")
print(f"Train rows:   {len(train_df)}")
print(f"Val rows:     {len(val_df)}")