#  make_pad_csv.py
# luo pad_train.csv ja pad_test.csv  PAD-UFES-20 kansioon.

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Polku metadataan
meta_path = Path("../../data/PAD-UFES-20/metadata.csv")

print("Luetaan metadata:", meta_path)
df = pd.read_csv(meta_path)

# Poista .png päätteen img_id:stä
df["image_id"] = df["img_id"].str.replace(".png", "", regex=False)

# Luo binääriluokka: MEL = 1, muut = 0
df["label"] = (df["diagnostic"] == "MEL").astype(int)

print("\nLuokkajakauma:")
print(df["label"].value_counts())

# Valitaan vain kaksi saraketta
df = df[["image_id", "label"]]

# Train-test split 80/20
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

output_dir = Path("../../data/PAD-UFES-20")
train_df.to_csv(output_dir / "pad_train.csv", index=False)
test_df.to_csv(output_dir / "pad_test.csv", index=False)

print("\nTiedostot luotu:")
print(output_dir / "pad_train.csv")
print(output_dir / "pad_test.csv")
