from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


AFFECTNET8_CLASS_NAMES = (
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
    "contempt",
)


class AffectNet8ManifestDataset(Dataset):
    """AffectNet-8 loaded from the immutable locked manifests."""

    def __init__(
        self,
        manifest_csv: Union[str, Path],
        image_root: Union[str, Path],
        transform: Optional[Callable] = None,
        validate_paths: bool = False,
    ) -> None:
        self.manifest_csv = Path(manifest_csv)
        self.image_root = Path(image_root)
        self.transform = transform

        if not self.manifest_csv.is_file():
            raise FileNotFoundError(
                f"Manifest does not exist: {self.manifest_csv}"
            )

        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"Image root does not exist: {self.image_root}"
            )

        dataframe = pd.read_csv(
            self.manifest_csv,
            low_memory=False,
        )

        required_columns = {
            "path",
            "label",
        }

        missing_columns = (
            required_columns
            - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Manifest is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        dataframe = dataframe[
            ["path", "label"]
        ].copy()

        dataframe["path"] = (
            dataframe["path"].astype(str)
        )

        dataframe["label"] = (
            dataframe["label"].astype(int)
        )

        invalid_labels = sorted(
            set(dataframe["label"])
            - set(range(8))
        )

        if invalid_labels:
            raise ValueError(
                "Invalid AffectNet-8 labels: "
                f"{invalid_labels}"
            )

        duplicate_count = int(
            dataframe["path"]
            .duplicated()
            .sum()
        )

        if duplicate_count:
            raise ValueError(
                "Manifest contains duplicate paths: "
                f"{duplicate_count}"
            )

        self.relative_paths: List[str] = (
            dataframe["path"].tolist()
        )

        self.targets: List[int] = (
            dataframe["label"].tolist()
        )

        self.paths: List[Path] = [
            self.image_root / relative_path
            for relative_path
            in self.relative_paths
        ]

        self.classes = list(
            AFFECTNET8_CLASS_NAMES
        )

        self.class_to_idx: Dict[str, int] = {
            class_name: index
            for index, class_name
            in enumerate(self.classes)
        }

        if validate_paths:
            missing_paths = [
                str(path)
                for path in self.paths
                if not path.is_file()
            ]

            if missing_paths:
                preview = "\n".join(
                    missing_paths[:20]
                )

                raise FileNotFoundError(
                    f"{len(missing_paths)} AffectNet-8 "
                    f"images are missing.\n"
                    f"Examples:\n{preview}"
                )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image_path = self.paths[index]
        label = self.targets[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB").copy()
        except Exception as exc:
            raise RuntimeError(
                "Failed to decode AffectNet-8 image: "
                f"{image_path}"
            ) from exc

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "label": torch.tensor(
                label,
                dtype=torch.long,
            ),
            "path": str(image_path),
            "relative_path": (
                self.relative_paths[index]
            ),
            "index": torch.tensor(
                index,
                dtype=torch.long,
            ),
        }

    def get_labels(self) -> List[int]:
        return self.targets
