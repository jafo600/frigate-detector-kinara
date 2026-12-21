"""Kinara DVAPI inference backend.

The proprietary Kinara SDK is loaded lazily. Importing this module does not
require the SDK to be installed.
"""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from pathlib import Path
from time import perf_counter_ns
from types import ModuleType
from typing import Any

import numpy as np

from frigate_detector_kinara.runtime.backend.base import Tensor
from frigate_detector_kinara.runtime.backend.dvapi_profiler import (
    DvapiProfiler,
    read_stats,
)
from frigate_detector_kinara.runtime.exceptions import (
    KinaraConfigurationError,
    KinaraConnectionError,
    KinaraInferenceError,
    KinaraModelError,
    KinaraSdkNotAvailableError,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEFAULT_MODEL_NAME = "yolov8n"
DEFAULT_TIMEOUT_MS = 60_000
DEFAULT_SDK_ROOT = Path("/opt/kinara")


class DvapiBackend:
    """Inference backend using the proprietary Kinara DVAPI SDK."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        socket_path: str | Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        sdk_root: str | Path | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        """Configure the DVAPI backend without opening a connection."""
        self.host = host or os.environ.get("KINARA_HOST", DEFAULT_HOST)

        if socket_path is None:
            socket_path = os.environ.get("KINARA_SOCKET_PATH") or None
        self.socket_path: str | None = None
        self.port = DEFAULT_PORT
        if socket_path is not None:
            if not isinstance(socket_path, (str, Path)):
                raise KinaraConfigurationError("Expected a socket string or Path.")
            path = str(socket_path)
            if (
                not Path(path).is_absolute()
                or "\x00" in path
                or path.rsplit("/", 1)[-1] in ("", ".", "..")
            ):
                raise KinaraConfigurationError(
                    f"Expected an absolute Unix socket file path, got {path!r}."
                )
            self.socket_path = path
        else:
            self.port = (
                port
                if port is not None
                else int(os.environ.get("KINARA_PORT", str(DEFAULT_PORT)))
            )
            if not 1 <= self.port <= 65_535:
                raise KinaraConfigurationError(
                    f"Kinara port must be between 1 and 65535, got {self.port}."
                )

        if timeout_ms <= 0:
            raise KinaraConfigurationError(
                f"Inference timeout must be positive, got {timeout_ms}."
            )

        self.model_name = model_name
        self.sdk_root = Path(
            sdk_root
            or os.environ.get("DV_TGT_ROOT", str(DEFAULT_SDK_ROOT))
        )
        self.timeout_ms = timeout_ms
        self._profiler = DvapiProfiler.from_env()

        self._dvapi: ModuleType | None = None
        self._session: Any = None
        self._endpoint: Any = None
        self._model: Any = None

    @property
    def is_ready(self) -> bool:
        """Return whether the backend has an active model and endpoint."""
        return (
            self._session is not None
            and self._endpoint is not None
            and self._model is not None
        )

    @property
    def output_params(self) -> tuple[Any, ...]:
        """Return output metadata for the loaded model."""
        if self._model is None:
            raise KinaraModelError(
                "Load a Kinara model before reading output metadata."
            )
        return tuple(self._model.output_param)

    def _load_sdk(self) -> ModuleType:
        """Load and return the proprietary DVAPI Python module."""
        if self._dvapi is not None:
            return self._dvapi

        candidates = (
            self.sdk_root / "x86/include",
            self.sdk_root / "art/linux/x86/include",
        )
        dvapi_path = next(
            (candidate for candidate in candidates
             if (candidate / "dvapi.py").is_file()),
            None,
        )

        if dvapi_path is None:
            raise KinaraSdkNotAvailableError(
                "Kinara SDK Python API (dvapi.py) not found under "
                f"{self.sdk_root}. Set DV_TGT_ROOT or pass sdk_root."
            )

        if dvapi_path == self.sdk_root / "x86/include":
            os.environ.pop("DV_TGT_ROOT", None)
        else:
            os.environ["DV_TGT_ROOT"] = str(self.sdk_root)

        path_string = str(dvapi_path)
        if path_string not in sys.path:
            sys.path.insert(0, path_string)

        try:
            import dvapi
        except (ImportError, OSError) as exc:
            raise KinaraSdkNotAvailableError(
                f"Unable to import the Kinara DVAPI SDK from {dvapi_path}."
            ) from exc

        self._dvapi = dvapi
        return dvapi

    @staticmethod
    def _needs_session_workaround(dvapi: ModuleType) -> bool:
        """Select the session path before either API allocates a native session."""
        try:
            read_version = dvapi.dv_get_client_lib_version
        except AttributeError:
            return True  # Legacy SDK without version reporting.

        try:
            result = read_version()
            if result is None:
                raise ValueError("DVAPI returned no version")
            version = (result.major, result.minor, result.patch, result.patch_minor)
            if any(type(n) is not int or not 0 <= n <= 255 for n in version):
                raise ValueError("Invalid DVAPI version fields")
        except Exception as exc:
            raise KinaraSdkNotAvailableError(
                "Unable to read the DVAPI client library version."
            ) from exc

        if version == (3, 0, 0, 0):
            return False
        if version[0] == 2:
            # SDK 2.x compatibility has not been validated on hardware.
            return True
        raise KinaraSdkNotAvailableError(
            f"Unsupported DVAPI client library version: {version!r}."
        )

    def _create_session(self, dvapi: ModuleType) -> Any:
        """Open once. A constructor failure can leave a native session open."""
        needs_workaround = self._needs_session_workaround(dvapi)
        if self.socket_path is not None:
            if needs_workaround:
                raise KinaraSdkNotAvailableError(
                    "Unix socket transport requires DVAPI 3.0.0.0."
                )
            factory = getattr(dvapi.DVSession, "create_via_unix_socket", None)
            if not callable(factory):
                raise KinaraSdkNotAvailableError(
                    "DVAPI 3.0.0.0 lacks the public Unix socket session factory."
                )
            try:
                status, session = factory(self.socket_path)
            except Exception as exc:
                raise KinaraConnectionError(
                    f"Unix socket connection failed at {self.socket_path!r} "
                    "before the SDK returned a status."
                ) from exc
            if status != dvapi.dv_status_code.DV_SUCCESS or session is None:
                raise KinaraConnectionError(
                    "Unable to connect to the Kinara inference proxy at "
                    f"{self.socket_path!r}; status={status}."
                )
            return session

        if not needs_workaround:
            factory = getattr(dvapi.DVSession, "create_via_tcp_ipv4_socket", None)
            if not callable(factory):
                raise KinaraSdkNotAvailableError(
                    "DVAPI 3.0.0.0 lacks the public TCP session factory."
                )
            status, session = factory(self.host, self.port)
            if (
                status != dvapi.dv_status_code.DV_SUCCESS
                or session is None
            ):
                raise KinaraConnectionError(
                    "Unable to connect to the Kinara inference proxy at "
                    f"{self.host}:{self.port}; status={status}."
                )
            return session

        # Bypass DVSession.__init__ and its unsafe socket_str UTF-8 decode.
        status, raw_session = (
            dvapi.dv_session_create_via_tcp_ipv4_socket(
                self.host,
                self.port,
            )
        )

        if (
            status != dvapi.dv_status_code.DV_SUCCESS
            or not raw_session
        ):
            raise KinaraConnectionError(
                "Unable to connect to the Kinara inference proxy at "
                f"{self.host}:{self.port}; status={status}."
            )

        session = dvapi.DVSession.__new__(dvapi.DVSession)
        session._session = raw_session
        session.handle = raw_session[0].handle
        session.socket_type = raw_session[0].socket_type
        session.socket_str = f"{self.host}:{self.port}"
        session.options = None
        session.fault_callback_ptr = None
        session.power_state_callback_ptr = None
        session._ep_list = None
        session.ep_list = []
        session.inf_map = {}

        return session

    def load_model(self, model_path: str) -> None:
        """Connect to the Kinara proxy and load a compiled DVM model."""
        path = Path(model_path)

        if not path.is_file():
            raise KinaraModelError(
                f"Kinara model file does not exist: {path}"
            )

        if self.is_ready:
            self.close()

        dvapi = self._load_sdk()
        session = self._create_session(dvapi)

        try:
            status, endpoints = session.get_endpoint_list()

            if (
                status != dvapi.dv_status_code.DV_SUCCESS
                or not endpoints
            ):
                raise KinaraConnectionError(
                    "No active Kinara Ara-2 endpoint is available; "
                    f"status={status}."
                )

            endpoint = endpoints[0]

            status, model = session.load_model_from_file(
                endpoint,
                str(path),
                model_name=self.model_name,
            )

            if (
                status != dvapi.dv_status_code.DV_SUCCESS
                or model is None
            ):
                raise KinaraModelError(
                    "Unable to load the Kinara DVM model; "
                    f"status={status}."
                )

        except Exception:
            with suppress(Exception):
                session.close()
            raise

        self._session = session
        self._endpoint = endpoint
        self._model = model
        if self._profiler is not None:
            self._profiler.reset()
            with suppress(Exception):
                self._profiler.log_compiler(model)

    def infer(self, input_tensor: Tensor) -> list[Tensor]:
        """Run synchronous inference and return output tensors."""
        profiler = self._profiler
        if profiler is not None:
            start = perf_counter_ns()
        if not self.is_ready:
            raise KinaraInferenceError(
                "The DVAPI backend is not ready. "
                "Load a model before inference."
            )

        dvapi = self._load_sdk()
        array = np.asarray(input_tensor)

        input_param = self._model.input_param[0]
        expected_shape = (
            input_param.nch,
            input_param.height,
            input_param.width,
        )

        if array.shape != expected_shape:
            raise KinaraInferenceError(
                f"Invalid input shape {array.shape}; "
                f"expected {expected_shape}."
            )

        if array.dtype != np.int8:
            raise KinaraInferenceError(
                f"Invalid input dtype {array.dtype}; expected int8."
            )

        if profiler is not None:
            validated = perf_counter_ns()
        contiguous = np.ascontiguousarray(array)
        if profiler is not None:
            converted = perf_counter_ns()
        sdk_tensor = dvapi.DVTensor(contiguous, input_param)
        del contiguous
        if profiler is not None:
            constructed = perf_counter_ns()

        status, response = self._model.infer_sync(
            [sdk_tensor],
            timeout=self.timeout_ms,
            endpoint=self._endpoint,
        )
        if profiler is not None:
            inferred = perf_counter_ns()

        if (
            status != dvapi.dv_status_code.DV_SUCCESS
            or response is None
        ):
            raise KinaraInferenceError(
                f"Kinara inference failed; status={status}."
            )

        try:
            if profiler is not None:
                extracting = perf_counter_ns()
            output_map = response.get_output_tensors()
            if profiler is not None:
                extracted = perf_counter_ns()
            outputs: list[Tensor] = []

            for index in sorted(output_map):
                raw = np.ascontiguousarray(
                    output_map[index].numpy_data
                ).view(np.uint8)
                output_param = self._model.output_param[index]

                bpp = output_param.bpp
                signed = output_param.postprocess_param.is_signed

                if bpp not in (1, 2, 4):
                    raise KinaraInferenceError(
                        f"Unsupported output element size: {bpp} bytes."
                    )

                dtype = np.dtype(
                    ("i" if signed else "u") + str(bpp)
                ).newbyteorder("<")

                expected_elements = (
                    output_param.nch * output_param.height
                )
                expected_bytes = expected_elements * bpp

                if raw.size != expected_bytes:
                    raise KinaraInferenceError(
                        f"Output tensor {index} has {raw.size} bytes; "
                        f"expected {expected_bytes}."
                    )

                outputs.append(
                    raw.view(dtype)
                    .reshape(output_param.nch, output_param.height)
                    .copy()
                )

            if profiler is not None:
                copied = perf_counter_ns()
                stats: dict[str, float] = {}
                with suppress(Exception):
                    stats = read_stats(response)
                cleaning = perf_counter_ns()
        finally:
            del response

        if profiler is not None:
            end = perf_counter_ns()
            stages = {
                "validation": validated - start,
                "contiguous": converted - validated,
                "dv_tensor": constructed - converted,
                "infer_sync": inferred - constructed,
                "extraction": extracted - extracting,
                "conversion_copy": copied - extracted,
                "cleanup": end - cleaning,
            }
            stages["unaccounted"] = end - start - sum(stages.values())
            stages["total"] = end - start
            with suppress(Exception):
                profiler.record(stages, stats)
        return outputs

    def close(self) -> None:
        """Release model and session resources."""
        if self._profiler is not None:
            self._profiler.reset()
        if self._model is not None:
            with suppress(Exception):
                self._model.unload()

        if self._session is not None:
            with suppress(Exception):
                self._session.close()

        self._model = None
        self._endpoint = None
        self._session = None
