import pandas as pd
from pathlib import Path

raw = Path("/home/hifza/Datasets/AffectNet_raw")
imgroot = raw / "Manually_Annotated_Images"

missing = []
found = 0

for csv_name in ["training.csv", "validation.csv"]:
    df = pd.read_csv(raw / csv_name)
    df = df[df["expression"].between(0, 7)]

    for rel in df["subDirectory_filePath"]:
        if (imgroot / rel).exists():
            found += 1
        else:
            missing.append(rel)

print("Found:", found)
print("Missing:", len(missing))

with open(raw / "missing_files.txt", "w") as f:
    for rel in missing:
        f.write(rel + "\n")
