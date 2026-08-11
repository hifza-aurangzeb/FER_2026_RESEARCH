import csv, os, shutil
from pathlib import Path

LOCKED = Path("/home/hifza/Datasets/AffectNet_LOCKED")
RAW_IMG = Path("/home/hifza/Datasets/AffectNet_raw/Manually_Annotated_Images")

def build(split, num_classes):
    out = Path(f"/home/hifza/Datasets/POSTER_AffectNet_LOCKED_{num_classes}")
    if split == "train" and out.exists():
        shutil.rmtree(out)

    csv_file = LOCKED / f"{split}_{num_classes}class.csv"
    out_split = out / ("train" if split == "train" else "valid")

    made = 0
    with open(csv_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row["path"]
            label = row["label"]

            src = RAW_IMG / rel
            if not src.exists():
                continue

            safe_name = rel.replace("/", "__")
            dst = out_split / label / safe_name
            dst.parent.mkdir(parents=True, exist_ok=True)

            if not dst.exists():
                os.symlink(src, dst)
                made += 1

    print(f"{num_classes}-class {split}: {made}")

for c in [7, 8]:
    build("train", c)
    build("val", c)

print("Done.")
