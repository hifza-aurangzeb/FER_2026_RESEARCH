from pathlib import Path
from collections import Counter

# -----------------------------
# CONFIG
# -----------------------------
ROOT = Path("/home/hifza/Datasets/AffectNet_raw")

TRAIN_CSV = ROOT / "training.csv"
VAL_CSV   = ROOT / "validation.csv"


# -----------------------------
# SIMPLE CSV PARSER (NO PANDAS)
# -----------------------------
def read_csv_simple(path):
    data = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split(",")

        for line in f:
            parts = line.strip().split(",")

            # skip broken lines
            if len(parts) != len(header):
                continue

            row = dict(zip(header, parts))
            data.append(row)

    return data


# -----------------------------
# LOAD DATA
# -----------------------------
print("Loading CSV files...")

train = read_csv_simple(TRAIN_CSV)
val   = read_csv_simple(VAL_CSV)

print("\nTotal samples:")
print("Train:", len(train))
print("Val  :", len(val))


# -----------------------------
# CLASS DISTRIBUTION
# -----------------------------
print("\nClass distribution (TRAIN):")

train_counter = Counter()

for r in train:
    try:
        label = int(r["expression"])
        train_counter[label] += 1
    except:
        pass

for k in sorted(train_counter.keys()):
    print(f"Class {k}: {train_counter[k]}")


print("\nClass distribution (VAL):")

val_counter = Counter()

for r in val:
    try:
        label = int(r["expression"])
        val_counter[label] += 1
    except:
        pass

for k in sorted(val_counter.keys()):
    print(f"Class {k}: {val_counter[k]}")


# -----------------------------
# SPLIT CONSISTENCY CHECK
# -----------------------------
print("\nChecking split overlap...")

train_ids = set()
val_ids = set()

for r in train:
    if "subDirectory_filePath" in r:
        train_ids.add(r["subDirectory_filePath"])

for r in val:
    if "subDirectory_filePath" in r:
        val_ids.add(r["subDirectory_filePath"])

overlap = train_ids.intersection(val_ids)

print("Train IDs:", len(train_ids))
print("Val IDs  :", len(val_ids))
print("Overlap  :", len(overlap))


# -----------------------------
# BASIC SANITY CHECKS
# -----------------------------
print("\nSanity checks:")

if len(overlap) == 0:
    print("✔ No leakage between train and val")
else:
    print("✘ WARNING: leakage detected!")

print("\nDone.")