from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


FER2013_CLASS_NAMES = (
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
)


class FER2013ManifestDataset(Dataset):
    """Canonical FER2013 dataset loaded from locked CSV manifests."""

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

        dataframe = pd.read_csv(self.manifest_csv)

        required_columns = {
            "path",
            "label",
        }

        missing_columns = (
            required_columns - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Manifest is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        dataframe = dataframe.copy()

        dataframe["path"] = (
            dataframe["path"].astype(str)
        )

        dataframe["label"] = (
            dataframe["label"].astype(int)
        )

        invalid_labels = sorted(
            set(dataframe["label"]) - set(range(7))
        )

        if invalid_labels:
            raise ValueError(
                f"Invalid FER2013 labels: {invalid_labels}"
            )

        if dataframe["path"].duplicated().any():
            duplicate_count = int(
                dataframe["path"].duplicated().sum()
            )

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
            for relative_path in self.relative_paths
        ]

        self.classes = list(
            FER2013_CLASS_NAMES
        )

        self.class_to_idx: Dict[str, int] = {
            class_name: index
            for index, class_name
            in enumerate(self.classes)
        }

        if "image" in dataframe.columns:
            self.image_names = (
                dataframe["image"]
                .astype(str)
                .tolist()
            )
        else:
            self.image_names = [
                Path(relative_path).name
                for relative_path
                in self.relative_paths
            ]

        if "original_split" in dataframe.columns:
            self.original_splits = (
                dataframe["original_split"]
                .astype(str)
                .tolist()
            )
        else:
            self.original_splits = [
                "unknown"
                for _ in self.relative_paths
            ]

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
                    f"{len(missing_paths)} FER2013 "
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
                # FER2013 is grayscale, but POSTER V2
                # expects three-channel RGB input.
                image = image.convert("RGB").copy()
        except Exception as exc:
            raise RuntimeError(
                "Failed to decode FER2013 image: "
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
            "image_name": (
                self.image_names[index]
            ),
            "original_split": (
                self.original_splits[index]
            ),
            "index": torch.tensor(
                index,
                dtype=torch.long,
            ),
        }

    def get_labels(self) -> List[int]:
        return self.targets
