from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from rrlfer.training.experiment import (
    RRLExperimentConfig,
    _architecture_name,
    create_objective,
)


ROOT = Path(
    "/home/hifza/RRL_FER"
)

SCRIPT = (
    ROOT
    / "scripts/hccdc_stage2_suite.py"
)


def module():
    spec = importlib.util.spec_from_file_location(
        "hccdc_stage2_suite_test",
        SCRIPT,
    )

    assert spec is not None
    assert spec.loader is not None

    value = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        value
    )

    return value


def base_config(
    mode,
):
    return RRLExperimentConfig(
        dataset="rafdb",
        output_dir=Path("/tmp/x"),
        seed=42,
        device="cpu",
        epochs=200,
        patience=200,
        batch_size=8,
        workers=0,
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        ema_decay=0.99,
        lambda_availability=1.0,
        lambda_stability=1.0,
        lambda_usefulness=1.0,
        lambda_regional=0.5,
        initial_residual_scale=0.128,
        classification_fusion_enabled=(
            mode == "off"
        ),
        decision_rectifier_enabled=False,
        hccdc_mode=mode,
    )


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("off", "RRL-P-v2.4"),
        ("c1", "RRL-P-HCCDC-C1"),
        ("c2", "RRL-P-HCCDC-C2"),
    ],
)
def test_architecture_name(
    mode,
    expected,
):
    config = base_config(
        mode
    )

    config.validate()

    assert (
        _architecture_name(
            config
        )
        == expected
    )


@pytest.mark.parametrize(
    "mode",
    [
        "c1",
        "c2",
    ],
)
def test_hccdc_config_is_valid(
    mode,
):
    config = base_config(
        mode
    )

    config.validate()

    objective = create_objective(
        num_classes=7,
        config=config,
        device=__import__(
            "torch"
        ).device("cpu"),
    )

    assert objective.hccdc_mode == mode


def test_hccdc_rejects_legacy_fusion():
    config = base_config(
        "c2"
    )

    config.classification_fusion_enabled = True

    with pytest.raises(
        ValueError,
        match="classification_fusion_enabled",
    ):
        config.validate()


def test_harness_arm_contract():
    value = module()

    assert value.ARMS == (
        "C0",
        "C1",
        "C2",
    )

    assert value.ARM_STORAGE == {
        "C0": "F00",
        "C1": "C1",
        "C2": "C2",
    }

    assert value.SEED == 42
    assert value.NTRAIN == 10429
    assert value.NVAL == 1842
    assert value.SCREENING_EPOCH == 40
    assert value.FORMAL_EPOCH == 200


def test_c1_c2_configs_are_matched_except_mode_and_output():
    value = module()

    c1 = value.build_rrl_config(
        arm="C1",
        output_root=Path("/tmp/h"),
        device="cpu",
        epochs=200,
        batch_size=8,
        workers=0,
        max_train_batches=None,
        max_eval_batches=None,
        log_interval=20,
    )

    c2 = value.build_rrl_config(
        arm="C2",
        output_root=Path("/tmp/h"),
        device="cpu",
        epochs=200,
        batch_size=8,
        workers=0,
        max_train_batches=None,
        max_eval_batches=None,
        log_interval=20,
    )

    d1 = c1.__dict__.copy()
    d2 = c2.__dict__.copy()

    d1.pop("output_dir")
    d2.pop("output_dir")

    assert d1.pop(
        "hccdc_mode"
    ) == "c1"

    assert d2.pop(
        "hccdc_mode"
    ) == "c2"

    assert d1 == d2
