import hashlib
import os
from pathlib import Path


EXPECTED_SHA256 = {
    "mobilefacenet_model_best.pth.tar":
        "b994af026bfddbafc507a6f1c8737a9896bab20ed2b0cfb6ae90b81736970313",
    "ir50.pth":
        "f696a1d2216439c05dec042b42249a1c835f4a2106b91e14fbf09ed0fbd8acfa",
}


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def prepare_pretrained_contract():
    root = Path(__file__).resolve().parent

    # FERMam upstream model code uses ./models/pretrain/...
    os.chdir(root)

    pretrain_root = root / "models" / "pretrain"

    verified = {}

    for filename, expected_hash in EXPECTED_SHA256.items():
        path = pretrain_root / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Required pretrained artifact missing: {path}"
            )

        actual_hash = sha256_file(path)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Pretrained artifact SHA256 mismatch for {filename}\n"
                f"expected: {expected_hash}\n"
                f"actual:   {actual_hash}"
            )

        verified[filename] = {
            "sha256": actual_hash,
            "resolved_path": str(path.resolve()),
        }

    print("=" * 80)
    print("PRETRAINED ARTIFACT CONTRACT: PASS")

    for filename, info in verified.items():
        print(
            filename,
            info["sha256"],
            "->",
            info["resolved_path"],
        )

    print("=" * 80)

    return verified
