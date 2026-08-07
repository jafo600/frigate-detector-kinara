"""Tests for the Kinara DVAPI backend configuration."""

from pathlib import Path

import pytest

from frigate_detector_kinara.runtime.backend import DvapiBackend
from frigate_detector_kinara.runtime.exceptions import (
    KinaraConfigurationError,
    KinaraInferenceError,
    KinaraModelError,
)


def test_backend_starts_not_ready() -> None:
    """Backend should not be ready before a model is loaded."""
    backend = DvapiBackend()

    assert backend.is_ready is False


def test_backend_rejects_invalid_port() -> None:
    """Backend should reject ports outside the TCP range."""
    with pytest.raises(KinaraConfigurationError):
        DvapiBackend(port=0)


def test_backend_rejects_invalid_timeout() -> None:
    """Backend should reject non-positive inference timeouts."""
    with pytest.raises(KinaraConfigurationError):
        DvapiBackend(timeout_ms=0)


def test_backend_rejects_missing_model() -> None:
    """Backend should reject a model path that does not exist."""
    backend = DvapiBackend()

    with pytest.raises(KinaraModelError):
        backend.load_model("/missing/model.dvm")


def test_backend_rejects_inference_before_model_load() -> None:
    """Backend should reject inference before initialization."""
    backend = DvapiBackend()

    with pytest.raises(KinaraInferenceError):
        backend.infer([])


def test_backend_accepts_custom_configuration() -> None:
    """Backend should retain explicit connection and SDK settings."""
    backend = DvapiBackend(
        host="192.0.2.10",
        port=5500,
        model_name="test-model",
        sdk_root=Path("/custom/sdk"),
        timeout_ms=10_000,
    )

    assert backend.host == "192.0.2.10"
    assert backend.port == 5500
    assert backend.model_name == "test-model"
    assert backend.sdk_root == Path("/custom/sdk")
    assert backend.timeout_ms == 10_000
