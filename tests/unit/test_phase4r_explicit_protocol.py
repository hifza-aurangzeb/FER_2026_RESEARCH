from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import pytest

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.experiment import (
    RRLExperimentConfig,
)


PROJECT_ROOT = Path(
    "/home/hifza/RRL_FER"
)

TRAIN_SCRIPT = (
    PROJECT_ROOT
    / "scripts/train_rrl_p.py"
)


def load_train_module():
    specification = (
        importlib.util.spec_from_file_location(
            "train_rrl_p_phase4r_test",
            TRAIN_SCRIPT,
        )
    )

    assert specification is not None
    assert specification.loader is not None

    module = importlib.util.module_from_spec(
        specification
    )

    specification.loader.exec_module(
        module
    )

    return module


def test_model_factory_exposes_scale():
    signature = inspect.signature(
        build_locked_rrl_poster
    )

    assert (
        "initial_residual_scale"
        in signature.parameters
    )

    assert (
        signature.parameters[
            "initial_residual_scale"
        ].default
        == 0.128
    )


def test_experiment_config_exposes_scale():
    assert (
        "initial_residual_scale"
        in RRLExperimentConfig.__dataclass_fields__
    )


def test_valid_index_file(tmp_path):
    module = load_train_module()

    path = tmp_path / "indices.json"

    path.write_text(
        json.dumps([0, 2, 5]),
        encoding="utf-8",
    )

    assert module._load_indices_file(
        path
    ) == (0, 2, 5)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [0, 0],
        [-1, 2],
        [True, 2],
        [0, 1.5],
        {"indices": [0, 1]},
    ],
)
def test_invalid_index_files(
    tmp_path,
    payload,
):
    module = load_train_module()

    path = tmp_path / "indices.json"

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        module._load_indices_file(path)


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "-0.1",
        "nan",
        "inf",
        "-inf",
    ],
)
def test_invalid_residual_scale(value):
    module = load_train_module()

    with pytest.raises(ValueError):
        module._positive_finite_float(
            value
        )


def test_valid_residual_scale():
    module = load_train_module()

    assert (
        module._positive_finite_float(
            "0.064"
        )
        == 0.064
    )


def test_main_wires_index_files_and_scale(
    tmp_path,
    monkeypatch,
):
    import sys

    module = load_train_module()

    train_indices_path = (
        tmp_path / "train_indices.json"
    )

    evaluation_indices_path = (
        tmp_path / "evaluation_indices.json"
    )

    train_indices_path.write_text(
        json.dumps([0, 2, 4]),
        encoding="utf-8",
    )

    evaluation_indices_path.write_text(
        json.dumps([1, 3]),
        encoding="utf-8",
    )

    captured = {}

    def fake_run_training(config):
        captured["config"] = config
        return None

    monkeypatch.setattr(
        module,
        "run_training",
        fake_run_training,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_rrl_p.py",
            "--dataset",
            "rafdb",
            "--output-dir",
            str(tmp_path / "output"),
            "--train-indices-file",
            str(train_indices_path),
            "--evaluation-split",
            "train",
            "--evaluation-indices-file",
            str(evaluation_indices_path),
            "--initial-residual-scale",
            "0.256",
        ],
    )

    module.main()

    config = captured["config"]

    assert config.train_indices == (
        0,
        2,
        4,
    )

    assert config.evaluation_indices == (
        1,
        3,
    )

    assert (
        config.evaluation_split_override
        == "train"
    )

    assert (
        config.initial_residual_scale
        == 0.256
    )
