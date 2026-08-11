import csv
from pathlib import Path
from PIL import Image

LOCKED = Path("/home/hifza/Datasets/AffectNet_LOCKED")
IMG_ROOT = Path("/home/hifza/Datasets/AffectNet_raw/Manually_Annotated_Images")

known_bad = set()

for f in [
    "/home/hifza/Datasets/AffectNet_raw/bad_0to7.txt",
    "/home/hifza/Datasets/AffectNet_raw/missing_0to7.txt",
]:
    p = Path(f)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                known_bad.add(line)

def valid_image(rel):
    if rel in known_bad:
        return False
    p = IMG_ROOT / rel
    if not p.exists():
        return False
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False

for name in ["train_7class.csv", "val_7class.csv", "train_8class.csv", "val_8class.csv"]:
    src = LOCKED / name
    tmp = LOCKED / name.replace(".csv", "_clean.csv")

    kept = 0
    removed = 0

    with open(src) as f, open(tmp, "w", newline="") as out:
        reader = csv.DictReader(f)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            rel = row["path"]
            if valid_image(rel):
                writer.writerow(row)
                kept += 1
            else:
                removed += 1

    src.rename(LOCKED / name.replace(".csv", "_before_image_clean.csv"))
    tmp.rename(src)

    print(name, "kept:", kept, "removed:", removed)

print("Done.")
