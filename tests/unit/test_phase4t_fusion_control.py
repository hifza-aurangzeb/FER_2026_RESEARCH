from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.models.rrl_poster import RRLPoster
from rrlfer.training.experiment import (
    RRLExperimentConfig,
)


PROJECT_ROOT = Path("/home/hifza/RRL_FER")
TRAIN_SCRIPT = PROJECT_ROOT / "scripts/train_rrl_p.py"


def load_train_module():
    specification = importlib.util.spec_from_file_location(
        "train_rrl_p_phase4t_test",
        TRAIN_SCRIPT,
    )

    assert specification is not None
    assert specification.loader is not None

    module = importlib.util.module_from_spec(
        specification
    )

    specification.loader.exec_module(module)
    return module


def run_cli(
    tmp_path,
    monkeypatch,
    extra_arguments,
):
    module = load_train_module()
    captured = {}

    def fake_run_training(config):
        captured["config"] = config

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
            *extra_arguments,
        ],
    )

    module.main()
    return captured["config"]


def test_experiment_config_has_fusion_control():
    fields = RRLExperimentConfig.__dataclass_fields__

    assert "classification_fusion_enabled" in fields
    assert (
        fields[
            "classification_fusion_enabled"
        ].default
        is True
    )


def test_model_factory_has_fusion_control():
    signature = inspect.signature(
        build_locked_rrl_poster
    )

    assert (
        "classification_fusion_enabled"
        in signature.parameters
    )

    assert (
        signature.parameters[
            "classification_fusion_enabled"
        ].default
        is True
    )


def test_rrl_poster_has_fusion_control():
    constructor = inspect.signature(
        RRLPoster
    )

    forward = inspect.signature(
        RRLPoster.forward
    )

    assert (
        "classification_fusion_enabled"
        in constructor.parameters
    )

    assert (
        "enable_classification_fusion"
        in forward.parameters
    )


def test_cli_defaults_to_active_fusion(
    tmp_path,
    monkeypatch,
):
    config = run_cli(
        tmp_path,
        monkeypatch,
        [],
    )

    assert (
        config.classification_fusion_enabled
        is True
    )


def test_cli_can_disable_only_classification_fusion(
    tmp_path,
    monkeypatch,
):
    config = run_cli(
        tmp_path,
        monkeypatch,
        [
            "--disable-classification-fusion",
        ],
    )

    assert (
        config.classification_fusion_enabled
        is False
    )
