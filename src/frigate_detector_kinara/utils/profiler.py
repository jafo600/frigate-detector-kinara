"""Lightweight runtime profiler for Kinara inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field


@dataclass(slots=True)
class RuntimeProfiler:
    """Collect and periodically log average pipeline timings."""

    logger: logging.Logger
    interval: int = 100
    _samples: int = 0
    _totals_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.interval <= 0:
            raise ValueError("Profiler interval must be positive.")

    def record_ns(self, stage: str, elapsed_ns: int) -> None:
        """Add one timing measurement for a pipeline stage."""
        elapsed_ms = elapsed_ns / 1_000_000
        self._totals_ms[stage] = (
            self._totals_ms.get(stage, 0.0) + elapsed_ms
        )

    def finish_sample(self, total_elapsed_ns: int) -> None:
        """Finish one detection sample and log averages when ready."""
        self.record_ns("total", total_elapsed_ns)
        self._samples += 1

        if self._samples < self.interval:
            return

        averages = {
            stage: total / self._samples
            for stage, total in self._totals_ms.items()
        }

        self.logger.info(
            "Kinara profile avg/%d: "
            "prepare=%.3f ms, infer=%.3f ms, "
            "postprocess=%.3f ms, total=%.3f ms",
            self._samples,
            averages.get("prepare", 0.0),
            averages.get("infer", 0.0),
            averages.get("postprocess", 0.0),
            averages.get("total", 0.0),
        )

        self._samples = 0
        self._totals_ms.clear()
