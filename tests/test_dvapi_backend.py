"""Tests for the Kinara DVAPI backend configuration."""

from pathlib import Path

import pytest
import numpy as np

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


@pytest.mark.parametrize(
    ("dtype", "values", "signed"),
    [
        (np.uint16, [0, 32768, 65535], False),
        (np.int16, [-32768, 0, 32767], True),
        (np.int8, [-128, 0, 127], True),
    ],
)
def test_infer_decodes_output_tensor_dtype(dtype, values, signed) -> None:
    """Output bytes must be interpreted using the SDK tensor metadata."""
    from types import SimpleNamespace

    import numpy as np

    backend = DvapiBackend()
    expected = np.asarray(values, dtype=dtype).reshape(1, 3)
    raw = expected.tobytes()

    output_param = SimpleNamespace(
        nch=1,
        height=3,
        width=1,
        bpp=np.dtype(dtype).itemsize,
        postprocess_param=SimpleNamespace(is_signed=signed),
    )
    input_param = SimpleNamespace(nch=3, height=2, width=2)
    response = SimpleNamespace(
        get_output_tensors=lambda: {
            0: SimpleNamespace(
                numpy_data=np.frombuffer(raw, dtype=np.int8).copy()
            )
        }
    )
    model = SimpleNamespace(
        input_param=[input_param],
        output_param=[output_param],
        infer_sync=lambda *args, **kwargs: (0, response),
    )
    backend._model = model
    backend._session = object()
    backend._endpoint = object()
    backend._dvapi = SimpleNamespace(
        dv_status_code=SimpleNamespace(DV_SUCCESS=0),
        DVTensor=lambda array, param: (array, param),
    )

    result = backend.infer(np.zeros((3, 2, 2), dtype=np.int8))

    assert len(result) == 1
    assert result[0].dtype == expected.dtype
    np.testing.assert_array_equal(result[0], expected)


def test_create_session_uses_public_sdk_factory() -> None:
    """Prefer the public DVSession factory when the SDK provides it."""
    from types import SimpleNamespace

    expected_session = object()
    calls = []

    class FakeDVSession:
        @staticmethod
        def create_via_tcp_ipv4_socket(host, port):
            calls.append((host, port))
            return 0, expected_session

    fake_dvapi = SimpleNamespace(
        DVSession=FakeDVSession,
        dv_status_code=SimpleNamespace(DV_SUCCESS=0),
    )

    backend = DvapiBackend(host="192.0.2.10", port=5500)

    assert backend._create_session(fake_dvapi) is expected_session
    assert calls == [("192.0.2.10", 5500)]


def test_output_params_requires_loaded_model() -> None:
    """Output metadata must not be available before model loading."""
    backend = DvapiBackend()

    with pytest.raises(KinaraModelError):
        _ = backend.output_params


def test_output_params_exposes_loaded_model_metadata() -> None:
    """Output metadata should preserve the model's output ordering."""
    from types import SimpleNamespace

    backend = DvapiBackend()
    first = SimpleNamespace(nch=80, height=8400, bpp=2)
    second = SimpleNamespace(nch=4, height=8400, bpp=2)
    backend._model = SimpleNamespace(output_param=[first, second])

    assert backend.output_params == (first, second)
