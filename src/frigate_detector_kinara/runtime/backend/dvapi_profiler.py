"""Optional per-backend DVAPI timing and device statistics."""

from __future__ import annotations

import logging
import math
import os
from contextlib import suppress
from numbers import Real

from frigate_detector_kinara.runtime.exceptions import KinaraConfigurationError

logger = logging.getLogger(__name__)

_FIELDS = (
    "ep_hw_sys_clk",
    "ep_hw_dram_clk",
    "ep_hw_total_inference_cycles",
    "ep_hw_fp_cycles",
    "input_transfer_time",
    "output_transfer_time",
)
_METRICS = (*_FIELDS, "hw_ms", "fp_ms")


def _number(stats: object, name: str) -> float | None:
    """Read one optional SDK field without retaining the native object."""
    try:
        value = getattr(stats, name)
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    except Exception:
        # A vendor property can raise even when the field exists.
        return None
    return None


def read_stats(response: object) -> dict[str, float]:
    """Snapshot available device measurements while the response is alive."""
    try:
        stats = getattr(response, "stats", None)
    except Exception:
        return {}
    if stats is None:
        return {}

    values: dict[str, float] = {}
    all_zero = True
    for name in _FIELDS:
        value = _number(stats, name)
        if value != 0:  # Includes missing or invalid fields (None).
            all_zero = False
        if value is None:
            continue
        if name.endswith("_cycles") and not value.is_integer():
            continue
        if value == 0 and name.endswith(("_clk", "inference_cycles")):
            continue
        values[name] = value

    # Conservative heuristic only. AraRT has not been observed to use
    # a fully zeroed structure as an unavailable-statistics sentinel.
    if all_zero:
        return {}

    total = values.get("ep_hw_total_inference_cycles")
    if total is not None and values.get("ep_hw_fp_cycles", 0) > total:
        del values["ep_hw_fp_cycles"]

    clock = values.get("ep_hw_sys_clk")
    if clock is not None:
        for field, metric in (
            ("ep_hw_total_inference_cycles", "hw_ms"),
            ("ep_hw_fp_cycles", "fp_ms"),
        ):
            if field in values:
                duration = values[field] / clock / 1000
                if math.isfinite(duration):
                    values[metric] = duration
    return values


class DvapiProfiler:
    """Keep only scalar measurements from successful calls in this window."""

    @classmethod
    def from_env(cls) -> DvapiProfiler | None:
        flag = os.getenv("KINARA_DVAPI_PROFILE", "").strip().lower()
        if flag not in {"1", "true", "yes", "on"}:
            return None
        try:
            interval = int(os.getenv("KINARA_DVAPI_PROFILE_INTERVAL", "100"))
            if interval <= 0:
                raise ValueError
        except ValueError as exc:
            raise KinaraConfigurationError(
                "KINARA_DVAPI_PROFILE_INTERVAL must be a positive integer."
            ) from exc
        return cls(interval)

    def __init__(self, interval: int) -> None:
        self.interval = interval
        self.reset()

    def reset(self) -> None:
        self.samples = 0
        self.host_ns: dict[str, int] = {}
        self.means: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def record(self, stages: dict[str, int], stats: dict[str, float]) -> None:
        self.samples += 1
        for key, elapsed in stages.items():
            self.host_ns[key] = self.host_ns.get(key, 0) + elapsed
        for key, value in stats.items():
            count = self.counts.get(key, 0) + 1
            self.counts[key] = count
            mean = self.means.get(key, 0.0)
            self.means[key] = mean + (value - mean) / count

        if self.samples == self.interval:
            try:
                host = " ".join(
                    f"{key}={ns / self.samples / 1e6:.4f}"
                    for key, ns in self.host_ns.items()
                )
                device = " ".join(
                    f"{key}={self.means[key]:.9g}(n={self.counts[key]})"
                    if key in self.means
                    else f"{key}=NA(n=0)"
                    for key in _METRICS
                )
                logger.info(
                    "Kinara DVAPI samples=%d host_avg_ms[%s] device_avg[%s]",
                    self.samples,
                    host,
                    device,
                )
            finally:
                self.reset()

    @staticmethod
    def log_compiler(model: object) -> None:
        """Log each compiler configuration once per load. DDR units are unknown."""
        for stats in getattr(model, "compiler_stats", None) or ():
            with suppress(Exception):
                name = getattr(stats, "config_name", None)
                fields = {
                    key: value
                    for key in ("cycles", "ips", "ddr_bandwidth")
                    if (value := _number(stats, key)) is not None
                }
                ips = fields.get("ips")
                if ips and math.isfinite(1000 / ips):
                    fields["estimated_ms"] = 1000 / ips
                if fields or name:
                    logger.info(
                        "Kinara DVAPI compiler config_name=%r %s",
                        name,
                        " ".join(f"{key}={value:.9g}" for key, value in fields.items()),
                    )
