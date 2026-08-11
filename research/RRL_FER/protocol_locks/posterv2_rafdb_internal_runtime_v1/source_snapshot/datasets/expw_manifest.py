from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


EXPW_CLASS_NAMES = (
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
)


class ExpWManifestDataset(Dataset):
    """ExpW dataset loaded from a frozen benchmark manifest."""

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
                f"Manifest does not exist: "
                f"{self.manifest_csv}"
            )

        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"Image root does not exist: "
                f"{self.image_root}"
            )

        dataframe = pd.read_csv(
            self.manifest_csv
        )

        required_columns = {
            "relative_path",
            "label",
        }

        missing = (
            required_columns
            - set(dataframe.columns)
        )

        if missing:
            raise ValueError(
                "Manifest is missing columns: "
                f"{sorted(missing)}"
            )

        dataframe = dataframe.copy()

        dataframe["relative_path"] = (
            dataframe["relative_path"]
            .astype(str)
        )

        dataframe["label"] = (
            dataframe["label"].astype(int)
        )

        invalid_labels = sorted(
            set(dataframe["label"])
            - set(range(7))
        )

        if invalid_labels:
            raise ValueError(
                f"Invalid ExpW labels: "
                f"{invalid_labels}"
            )

        if dataframe[
            "relative_path"
        ].duplicated().any():
            raise ValueError(
                "Manifest contains duplicate paths."
            )

        self.relative_paths: List[str] = (
            dataframe["relative_path"]
            .tolist()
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
            EXPW_CLASS_NAMES
        )

        self.class_to_idx: Dict[str, int] = {
            class_name: index
            for index, class_name
            in enumerate(self.classes)
        }

        if "source_split_id" in dataframe:
            self.sample_ids = (
                dataframe["source_split_id"]
                .astype(str)
                .tolist()
            )
        else:
            self.sample_ids = [
                str(index)
                for index in range(len(dataframe))
            ]

        if validate_paths:
            missing_paths = [
                str(path)
                for path in self.paths
                if not path.is_file()
            ]

            if missing_paths:
                raise FileNotFoundError(
                    f"{len(missing_paths)} ExpW "
                    f"images are missing.\n"
                    + "\n".join(
                        missing_paths[:20]
                    )
                )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image_path = self.paths[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert(
                    "RGB"
                ).copy()
        except Exception as exc:
            raise RuntimeError(
                "Failed to decode ExpW image: "
                f"{image_path}"
            ) from exc

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "label": torch.tensor(
                self.targets[index],
                dtype=torch.long,
            ),
            "path": str(image_path),
            "relative_path": (
                self.relative_paths[index]
            ),
            "sample_id": (
                self.sample_ids[index]
            ),
            "index": torch.tensor(
                index,
                dtype=torch.long,
            ),
        }

    def get_labels(self) -> List[int]:
        return self.targets
