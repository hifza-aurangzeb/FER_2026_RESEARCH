import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path("/home/hifza/Datasets/AffectNet_raw")
IMG_ROOT = ROOT / "Manually_Annotated_Images"

OUT = Path("/home/hifza/Datasets/AffectNet_LOCKED")
OUT.mkdir(parents=True, exist_ok=True)

META = OUT / "meta"
META.mkdir(exist_ok=True)

# ---------------------------
# LABEL MAPS
# ---------------------------
MAP_7 = {
    "0": 0, "1": 1, "2": 2, "3": 3,
    "4": 4, "5": 5, "6": 6,
    "7": None, "8": None, "9": None, "10": None
}

MAP_8 = {
    "0": 0, "1": 1, "2": 2, "3": 3,
    "4": 4, "5": 5, "6": 6,
    "7": 7, "8": None, "9": None, "10": None
}

# ---------------------------
def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

# ---------------------------
def load_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows

# ---------------------------
def build_split(rows, label_map, name):
    seen = set()
    out_rows = []

    for r in rows:
        img_rel = r["subDirectory_filePath"]
        label = r["expression"]

        if label not in label_map:
            continue

        new_label = label_map[label]
        if new_label is None:
            continue

        img_path = IMG_ROOT / img_rel
        if not img_path.exists():
            continue

        h = md5_file(img_path)
        if h in seen:
            continue
        seen.add(h)

        out_rows.append((img_rel, new_label))

    out_file = OUT / f"{name}.csv"
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(out_rows)

    print(name, ":", len(out_rows))
    return out_rows

# ---------------------------
def save_meta():
    with open(META / "label_map_7.json", "w") as f:
        json.dump(MAP_7, f, indent=2)

    with open(META / "label_map_8.json", "w") as f:
        json.dump(MAP_8, f, indent=2)

# ---------------------------
def main():
    print("Loading CSV...")

    train = load_csv(ROOT / "training.csv")
    val = load_csv(ROOT / "validation.csv")

    print("Building 7-class")
    build_split(train, MAP_7, "train_7class")
    build_split(val, MAP_7, "val_7class")

    print("Building 8-class")
    build_split(train, MAP_8, "train_8class")
    build_split(val, MAP_8, "val_8class")

    save_meta()

    print("DONE - AffectNet LOCKED created")

# ---------------------------
if __name__ == "__main__":
    main()