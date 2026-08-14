import csv
from pathlib import Path

import cv2
import numpy as np
import torch.utils.data as data


class ControlledManifestDataset(data.Dataset):
    """
    Manifest-driven FER dataset.

    Important:
      - Uses project_unified_label, never ImageFolder alphabetical labels.
      - Reconstructs paths as image_root / relative_path.
      - Does not trust historical absolute_path fields.
      - Can optionally restrict rows using a frozen split-ID file.
    """

    def __init__(
        self,
        manifest,
        image_root,
        transform=None,
        allowed_ids_file=None,
        require_valid=True,
    ):
        self.manifest = Path(manifest)
        self.image_root = Path(image_root)
        self.transform = transform
        self.require_valid = bool(require_valid)

        if not self.manifest.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest}"
            )

        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"Image root not found: {self.image_root}"
            )

        allowed_ids = None

        if allowed_ids_file is not None:
            allowed_ids_file = Path(allowed_ids_file)

            if not allowed_ids_file.is_file():
                raise FileNotFoundError(
                    f"ID file not found: {allowed_ids_file}"
                )

            allowed_ids = {
                line.strip()
                for line in allowed_ids_file.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            }

        self.samples = []

        with self.manifest.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:
            reader = csv.DictReader(f)

            required = {
                "split_id",
                "relative_path",
                "project_unified_label",
                "project_unified_label_name",
            }

            missing = required - set(reader.fieldnames or [])

            if missing:
                raise RuntimeError(
                    f"Manifest {self.manifest} is missing "
                    f"required columns: {sorted(missing)}"
                )

            for row in reader:
                split_id = row["split_id"]

                if allowed_ids is not None and split_id not in allowed_ids:
                    continue

                if self.require_valid:
                    image_valid = row.get("image_valid", "1")

                    if str(image_valid) != "1":
                        continue

                relative_path = Path(row["relative_path"])
                image_path = self.image_root / relative_path

                self.samples.append({
                    "split_id": split_id,
                    "relative_path": str(relative_path),
                    "path": str(image_path),
                    "label": int(row["project_unified_label"]),
                    "label_name": row["project_unified_label_name"],
                })

        if allowed_ids is not None:
            observed = {x["split_id"] for x in self.samples}
            missing_ids = allowed_ids - observed

            if missing_ids:
                preview = sorted(missing_ids)[:10]

                raise RuntimeError(
                    f"{len(missing_ids)} requested split IDs were "
                    f"not found in {self.manifest}. "
                    f"Examples: {preview}"
                )

        self.targets = np.asarray(
            [x["label"] for x in self.samples],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        return self.targets.tolist()

    def __getitem__(self, index):
        sample = self.samples[index]

        image = cv2.imread(
            sample["path"],
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise RuntimeError(
                f"Failed to read image: {sample['path']} "
                f"(split_id={sample['split_id']})"
            )

        image = image[:, :, ::-1]

        if self.transform is not None:
            image = self.transform(image)

        return image, int(sample["label"]), sample["split_id"]
