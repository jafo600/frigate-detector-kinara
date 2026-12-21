"""Tests for the Kinara DVAPI backend configuration."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from frigate_detector_kinara.runtime.backend import DvapiBackend
from frigate_detector_kinara.runtime.exceptions import (
    KinaraConfigurationError,
    KinaraConnectionError,
    KinaraInferenceError,
    KinaraModelError,
    KinaraSdkNotAvailableError,
)


@pytest.fixture(autouse=True)
def clear_socket_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KINARA_SOCKET_PATH", raising=False)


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


Version = tuple[int, int, int, int]


def fake_sdk(version: Version | None, calls: Mock) -> ModuleType:
    class FakeDVSession:
        create_via_tcp_ipv4_socket = calls.public
        create_via_unix_socket = calls.unix

        def __init__(self) -> None:
            pytest.fail("Legacy constructor must be bypassed")

    sdk = ModuleType("dvapi")
    sdk.DVSession = FakeDVSession
    sdk.dv_status_code = SimpleNamespace(DV_SUCCESS=0)
    sdk.dv_session_create_via_tcp_ipv4_socket = calls.native
    if version is not None:
        major, minor, patch, patch_minor = version
        calls.version.return_value = SimpleNamespace(
            major=major, minor=minor, patch=patch, patch_minor=patch_minor
        )
        sdk.dv_get_client_lib_version = calls.version
    return sdk


@pytest.mark.parametrize("version", [None, (2, 1, 0, 4)])
def test_create_session_bypasses_constructor(version: Version | None) -> None:
    calls = Mock()
    sdk = fake_sdk(version, calls)
    raw = [SimpleNamespace(handle=42, socket_type=7, socket_str=b"\xff")]
    calls.native.return_value = (0, raw)
    backend = DvapiBackend(host="192.0.2.10", port=5500)

    session = backend._create_session(sdk)

    expected = [] if version is None else [call.version()]
    assert calls.mock_calls == [*expected, call.native("192.0.2.10", 5500)]
    assert isinstance(session, sdk.DVSession)
    assert session._session is raw
    assert session.handle == 42
    assert session.socket_type == 7
    assert session.socket_str == "192.0.2.10:5500"
    assert session.options is session.fault_callback_ptr is None
    assert session.power_state_callback_ptr is session._ep_list is None
    assert session.ep_list == []
    assert session.inf_map == {}


def test_create_session_uses_public_sdk_factory() -> None:
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    expected_session = object()
    calls.public.return_value = (0, expected_session)
    backend = DvapiBackend(host="192.0.2.10", port=5500)

    assert backend._create_session(sdk) is expected_session
    assert calls.mock_calls == [call.version(), call.public("192.0.2.10", 5500)]


@pytest.mark.parametrize(
    "version", [(3, 0, 0, 1), (3, 0, 1, 0), (3, 1, 0, 0), (4, 0, 0, 0)]
)
def test_unknown_version_never_connects(version: Version) -> None:
    calls = Mock()
    sdk = fake_sdk(version, calls)
    with pytest.raises(KinaraSdkNotAvailableError, match="Unsupported"):
        DvapiBackend()._create_session(sdk)
    assert calls.mock_calls == [call.version()]


@pytest.mark.parametrize(
    "result",
    [
        None,
        "3.0.0.0",
        SimpleNamespace(major=2, minor=1, patch=1),
        SimpleNamespace(major=2, minor=256, patch=0, patch_minor=0),
        SimpleNamespace(major=3, minor=False, patch=0, patch_minor=0),
    ],
)
def test_invalid_version_result_never_connects(result: object) -> None:
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    calls.version.return_value = result
    with pytest.raises(KinaraSdkNotAvailableError, match="read"):
        DvapiBackend()._create_session(sdk)
    assert calls.mock_calls == [call.version()]


def test_version_read_error_never_connects() -> None:
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    calls.version.side_effect = AttributeError("broken version reader")
    with pytest.raises(KinaraSdkNotAvailableError, match="read") as error:
        DvapiBackend()._create_session(sdk)
    assert error.value.__cause__ is calls.version.side_effect
    assert calls.mock_calls == [call.version()]


def test_missing_public_factory_never_connects() -> None:
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    del sdk.DVSession.create_via_tcp_ipv4_socket
    with pytest.raises(KinaraSdkNotAvailableError, match="factory"):
        DvapiBackend()._create_session(sdk)
    assert calls.mock_calls == [call.version()]


@pytest.mark.parametrize("version", [None, (2, 0, 0, 0), (3, 0, 0, 0)])
@pytest.mark.parametrize("status", [0, 1])
def test_connection_failure_is_final(version: Version | None, status: int) -> None:
    calls = Mock()
    sdk = fake_sdk(version, calls)
    public = version == (3, 0, 0, 0)
    factory = calls.public if public else calls.native
    factory.return_value = (status, object() if status else None)
    backend = DvapiBackend()
    with pytest.raises(KinaraConnectionError, match=f"status={status}"):
        backend._create_session(sdk)
    expected = [] if version is None else [call.version()]
    connect = call.public if public else call.native
    assert calls.mock_calls == [*expected, connect(backend.host, backend.port)]


def test_decode_error_does_not_reopen_session() -> None:
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    calls.public.side_effect = UnicodeDecodeError("utf8", b"\xff", 0, 1, "bad")
    backend = DvapiBackend()
    with pytest.raises(UnicodeDecodeError):
        backend._create_session(sdk)
    assert calls.mock_calls == [call.version(), call.public(backend.host, backend.port)]


def test_output_params_requires_loaded_model() -> None:
    """Output metadata must not be available before model loading."""
    backend = DvapiBackend()

    with pytest.raises(KinaraModelError):
        _ = backend.output_params


def test_output_params_exposes_loaded_model_metadata() -> None:
    """Output metadata should preserve the model's output ordering."""

    backend = DvapiBackend()
    first = SimpleNamespace(nch=80, height=8400, bpp=2)
    second = SimpleNamespace(nch=4, height=8400, bpp=2)
    backend._model = SimpleNamespace(output_param=[first, second])

    assert backend.output_params == (first, second)


SOCKET = "/run/kinara/proxy.sock"


@pytest.mark.parametrize("env", [None, ""])
def test_default_tcp(monkeypatch, env):
    if env is not None:
        monkeypatch.setenv("KINARA_SOCKET_PATH", env)
    calls = Mock()
    calls.public.return_value = (0, object())
    backend = DvapiBackend(host="localhost", port=5500)
    backend._create_session(fake_sdk((3, 0, 0, 0), calls))
    assert calls.mock_calls == [call.version(), call.public("localhost", 5500)]


@pytest.mark.parametrize("path", [SOCKET, Path(SOCKET), None])
def test_unix_selection(monkeypatch, path):
    monkeypatch.setenv("KINARA_SOCKET_PATH", SOCKET if path is None else "/other")
    monkeypatch.setenv("KINARA_PORT", "invalid")
    backend = DvapiBackend(socket_path=path, port=None if path is None else -1)
    calls = Mock()
    session = object()
    calls.unix.return_value = (0, session)
    assert backend._create_session(fake_sdk((3, 0, 0, 0), calls)) is session
    assert calls.mock_calls == [call.version(), call.unix(SOCKET)]


@pytest.mark.parametrize(
    "path",
    ["", " ", "relative.sock", Path("proxy"), "/a\0b", "/", "/run/", 42, b"Unix"],
)
def test_invalid_socket_path(monkeypatch, path):
    monkeypatch.setenv("KINARA_SOCKET_PATH", SOCKET)
    with pytest.raises(KinaraConfigurationError):
        DvapiBackend(socket_path=path)


def test_invalid_socket_environment(monkeypatch):
    monkeypatch.setenv("KINARA_SOCKET_PATH", "relative")
    with pytest.raises(KinaraConfigurationError):
        DvapiBackend()


@pytest.mark.parametrize("version", [None, (2, 1, 1, 0), (3, 0, 0, 1), (4, 0, 0, 0)])
def test_unix_requires_verified_sdk(version):
    calls = Mock()
    with pytest.raises(KinaraSdkNotAvailableError):
        DvapiBackend(socket_path=SOCKET)._create_session(fake_sdk(version, calls))
    assert calls.mock_calls == ([] if version is None else [call.version()])


@pytest.mark.parametrize("problem", ["missing", "noncallable", "malformed"])
def test_unix_rejects_invalid_api(problem):
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    if problem == "missing":
        del sdk.DVSession.create_via_unix_socket
    elif problem == "noncallable":
        sdk.DVSession.create_via_unix_socket = None
    else:
        calls.version.return_value = SimpleNamespace(major=3)
    with pytest.raises(KinaraSdkNotAvailableError):
        DvapiBackend(socket_path=SOCKET)._create_session(sdk)
    assert calls.mock_calls == [call.version()]


@pytest.mark.parametrize("status, session", [(0, None), (7, None), (7, object())])
def test_unix_failure_is_final(status, session):
    calls = Mock()
    calls.unix.return_value = (status, session)
    with pytest.raises(KinaraConnectionError, match=f"{SOCKET}.*status={status}"):
        DvapiBackend(socket_path=SOCKET)._create_session(fake_sdk((3, 0, 0, 0), calls))
    assert calls.mock_calls == [call.version(), call.unix(SOCKET)]


def test_unix_factory_exception_is_final():
    calls = Mock()
    calls.unix.side_effect = OSError("permission denied")
    with pytest.raises(KinaraConnectionError, match=SOCKET) as error:
        DvapiBackend(socket_path=SOCKET)._create_session(fake_sdk((3, 0, 0, 0), calls))
    assert error.value.__cause__ is calls.unix.side_effect
    assert calls.mock_calls == [call.version(), call.unix(SOCKET)]


def test_frigate_socket_lifecycle(monkeypatch, tmp_path, caplog):
    class DetectionApi:
        def __init__(self, config):
            pass

    with patch.dict(
        sys.modules,
        {
            "frigate.detectors.detection_api": SimpleNamespace(
                DetectionApi=DetectionApi
            ),
            "frigate_detector_kinara.frigate.config": SimpleNamespace(
                KinaraDetectorConfig=object
            ),
        },
    ):
        from frigate_detector_kinara.frigate.detectors.plugins import kinara

    monkeypatch.setenv("KINARA_SOCKET_PATH", SOCKET)
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    monkeypatch.setenv("KINARA_DVAPI_PROFILE_INTERVAL", "1")
    caplog.set_level("INFO")
    calls = Mock()
    sdk = fake_sdk((3, 0, 0, 0), calls)
    monkeypatch.setattr(DvapiBackend, "_load_sdk", lambda self: sdk)
    monkeypatch.setattr(kinara, "create_postprocessor", Mock())
    model_path = tmp_path / "model.dvm"
    model_path.touch()
    config = SimpleNamespace(
        host="localhost",
        port=5000,
        model_name="yolov8m",
        sdk_root=tmp_path,
        timeout_ms=123,
        model=SimpleNamespace(path=model_path, width=640, height=640),
    )
    endpoint = object()
    session = Mock()
    calls.unix.return_value = (0, session)
    session.get_endpoint_list.return_value = (0, [endpoint])
    model = Mock(
        compiler_stats=[],
        output_param=[],
        input_param=[SimpleNamespace(nch=3, height=2, width=2)],
    )
    session.load_model_from_file.return_value = (0, model)
    sdk.DVTensor = Mock()
    model.infer_sync.return_value = (0, SimpleNamespace(get_output_tensors=dict))
    detector = kinara.KinaraDetector(config)
    runtime = detector._runtime
    assert runtime.is_ready
    assert runtime.infer(np.zeros((3, 2, 2), dtype=np.int8)) == []
    assert "Kinara DVAPI samples=1" in caplog.text
    model.infer_sync.assert_called_once_with(
        [sdk.DVTensor.return_value], timeout=123, endpoint=endpoint
    )
    runtime.close()
    assert not runtime.is_ready
    session.get_endpoint_list.assert_called_once_with()
    session.load_model_from_file.assert_called_once_with(
        endpoint, str(model_path), model_name="yolov8m"
    )
    model.unload.assert_called_once_with()
    session.close.assert_called_once_with()
    assert calls.mock_calls == [call.version(), call.unix(SOCKET)]
