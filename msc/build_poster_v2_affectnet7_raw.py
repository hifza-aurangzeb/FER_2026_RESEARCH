import os, shutil
from pathlib import Path

SRC = Path("/home/hifza/Datasets/AffectNet_7class_raw_filtered_author_style")
OUT = Path("/home/hifza/Datasets/POSTER_AffectNet7_raw_filtered")

if OUT.exists():
    shutil.rmtree(OUT)

for split_src, split_out, ann_name in [
    ("train_set", "train", "train_annotations_7class.txt"),
    ("valid_set", "valid", "valid_annotations_7class.txt"),
]:
    img_dir = SRC / split_src / "images"
    ann = SRC / split_src / ann_name

    for line in ann.read_text().splitlines():
        name, label = line.split()
        src = img_dir / name
        dst = OUT / split_out / label / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            os.symlink(src, dst)

for split in ["train", "valid"]:
    print(split)
    total = 0
    for c in sorted((OUT/split).iterdir()):
        n = len(list(c.iterdir()))
        total += n
        print(c.name, n)
    print("total", total)

print("Done:", OUT)
