"""Contract tests for ModelsConfig random_state range validation."""

from __future__ import annotations

import pytest

from metrocycle.config import (
    HistGradientBoostingConfig,
    ModelsConfig,
    RidgeConfig,
)


def _make_models_config(random_state: object) -> ModelsConfig:
    return ModelsConfig(
        random_state=random_state,  # type: ignore[arg-type]
        calendar_features=("weekday", "mnth"),
        lag_steps=(1, 7),
        ridge=RidgeConfig(alpha=1.0),
        hist_gradient_boosting=HistGradientBoostingConfig(
            max_iter=100,
            learning_rate=0.1,
            max_depth=None,
            min_samples_leaf=20,
            l2_regularization=0.0,
        ),
    )


@pytest.mark.parametrize("random_state", [0, 2**32 - 1])
def test_models_config_accepts_random_state_boundaries(random_state: int) -> None:
    cfg = _make_models_config(random_state)
    assert cfg.random_state == random_state
    assert type(cfg.random_state) is int


def test_models_config_rejects_negative_random_state() -> None:
    with pytest.raises(ValueError, match=r"models\.random_state must be >= 0"):
        _make_models_config(-1)


def test_models_config_rejects_random_state_above_uint32_max() -> None:
    with pytest.raises(
        ValueError,
        match=rf"models\.random_state must be <= {2**32 - 1}",
    ):
        _make_models_config(2**32)


@pytest.mark.parametrize("bad_value", [True, False, 1.5, "42"])
def test_models_config_rejects_non_integer_and_bool_random_state(
    bad_value: object,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"models\.random_state must be an integer \(not bool\)",
    ):
        _make_models_config(bad_value)
