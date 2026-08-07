"""Kinara DVAPI inference backend.

The proprietary Kinara SDK is loaded lazily. Importing this module does not
require the SDK to be installed.
"""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from frigate_detector_kinara.runtime.backend.base import Tensor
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
        model_name: str = DEFAULT_MODEL_NAME,
        sdk_root: str | Path | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        """Configure the DVAPI backend without opening a connection."""
        self.host = host or os.environ.get("KINARA_HOST", DEFAULT_HOST)

        configured_port = (
            port
            if port is not None
            else int(os.environ.get("KINARA_PORT", str(DEFAULT_PORT)))
        )

        if not 1 <= configured_port <= 65_535:
            raise KinaraConfigurationError(
                f"Kinara port must be between 1 and 65535, got {configured_port}."
            )

        if timeout_ms <= 0:
            raise KinaraConfigurationError(
                f"Inference timeout must be positive, got {timeout_ms}."
            )

        self.port = configured_port
        self.model_name = model_name
        self.sdk_root = Path(
            sdk_root
            or os.environ.get("DV_TGT_ROOT", str(DEFAULT_SDK_ROOT))
        )
        self.timeout_ms = timeout_ms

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

    def _load_sdk(self) -> ModuleType:
        """Load and return the proprietary DVAPI Python module."""
        if self._dvapi is not None:
            return self._dvapi

        dvapi_path = self.sdk_root / "art/linux/x86/include"

        if not dvapi_path.is_dir():
            raise KinaraSdkNotAvailableError(
                "Kinara SDK Python API directory does not exist: "
                f"{dvapi_path}. Set DV_TGT_ROOT or pass sdk_root."
            )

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

    def _create_session(self, dvapi: ModuleType) -> Any:
        """Create a DVAPI session while avoiding the socket_str decode bug."""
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

    def infer(self, input_tensor: Tensor) -> list[Tensor]:
        """Run synchronous inference and return output tensors."""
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

        sdk_tensor = dvapi.DVTensor(
            np.ascontiguousarray(array),
            input_param,
        )

        status, response = self._model.infer_sync(
            [sdk_tensor],
            timeout=self.timeout_ms,
            endpoint=self._endpoint,
        )

        if (
            status != dvapi.dv_status_code.DV_SUCCESS
            or response is None
        ):
            raise KinaraInferenceError(
                f"Kinara inference failed; status={status}."
            )

        try:
            output_map = response.get_output_tensors()
            outputs: list[Tensor] = []

            for index in sorted(output_map):
                raw = output_map[index].numpy_data.copy()
                output_param = self._model.output_param[index]

                outputs.append(
                    raw.reshape(
                        output_param.nch,
                        output_param.height,
                    )
                )

            return outputs

        finally:
            del response

    def close(self) -> None:
        """Release model and session resources."""
        if self._model is not None:
            with suppress(Exception):
                self._model.unload()

        if self._session is not None:
            with suppress(Exception):
                self._session.close()

        self._model = None
        self._endpoint = None
        self._session = None
