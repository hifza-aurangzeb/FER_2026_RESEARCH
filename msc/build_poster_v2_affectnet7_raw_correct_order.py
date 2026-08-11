import os, shutil
from pathlib import Path
import pandas as pd

RAW = Path("/home/hifza/Datasets/AffectNet_raw")
IMG_ROOT = RAW / "Manually_Annotated_Images"
OUT = Path("/home/hifza/Datasets/POSTER_AffectNet7_raw_filtered_correct_order")

BAD = {
    "2/9db2af5a1da8bd77355e8c6a655da519a899ecc42641bf254107bfc0.jpg",
    "453/1df06efc5775f9035ee6e9223a361acef9454bf4bc9b8bdf5d729b7e.jpg",
}

# official AffectNet:
# 0 neutral, 1 happy, 2 sad, 3 surprise, 4 fear, 5 disgust, 6 anger
# POSTER V2 order:
# 0 surprise, 1 fear, 2 anger, 3 happy, 4 sad, 5 disgust, 6 neutral
MAP7 = {3:0, 4:1, 6:2, 1:3, 2:4, 5:5, 0:6}

if OUT.exists():
    shutil.rmtree(OUT)

def build(csv_name, split):
    df = pd.read_csv(RAW / csv_name)
    df = df[df["expression"].isin(MAP7.keys())].copy()
    df = df[~df["subDirectory_filePath"].isin(BAD)].copy()

    made = 0
    for _, row in df.iterrows():
        rel = row["subDirectory_filePath"]
        src = IMG_ROOT / rel
        if not src.exists():
            continue
        label = str(MAP7[int(row["expression"])])
        name = rel.replace("/", "__")
        dst = OUT / split / label / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src, dst)
            made += 1
    print(split, made)

build("training.csv", "train")
build("validation.csv", "valid")

for split in ["train", "valid"]:
    print("\n", split)
    total = 0
    for c in sorted((OUT/split).iterdir()):
        n = len(list(c.iterdir()))
        total += n
        print(c.name, n)
    print("total", total)

print("Done:", OUT)
