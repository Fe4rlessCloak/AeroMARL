"""Shared JSON/CSV serialization helpers for evaluation and training artifacts."""

from __future__ import annotations

import math
from typing import Any, Mapping

from aeromarl.checkpoint import CheckpointMetadata
from aeromarl.metrics import METRIC_NAMES, MetricSummary, MetricsSummary


def jsonable(value: Any) -> Any:
    """Recursively convert mappings/sequences to deterministic JSON types."""

    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def metadata_payload(
    metadata: CheckpointMetadata | Mapping[str, Any] | None,
) -> Any:
    """Return the shared JSON representation of checkpoint metadata."""

    if metadata is None:
        return None
    if isinstance(metadata, CheckpointMetadata):
        return metadata.to_dict()
    if isinstance(metadata, Mapping):
        return jsonable(metadata)
    return None


def finite_or_none(value: Any) -> float | None:
    """Return a finite float or ``None`` for non-finite values."""

    number = float(value)
    return number if math.isfinite(number) else None


def csv_float(value: Any) -> str:
    """Serialize a numeric CSV cell, blanking ``None`` and non-finite values."""

    if value is None:
        return ""
    number = float(value)
    return repr(number) if math.isfinite(number) else ""


def metric_summary_payload(
    summary: MetricSummary,
) -> dict[str, float | None]:
    """Return the JSON payload for one metric summary."""

    return {
        "mean": finite_or_none(summary.mean),
        "std": finite_or_none(summary.std),
    }


def metrics_payload(summary: MetricsSummary) -> dict[str, dict[str, Any]]:
    """Return JSON payloads for every metric summary in ``summary``."""

    return {
        name: metric_summary_payload(getattr(summary, name))
        for name in METRIC_NAMES
    }


def metric_summary_csv_fields() -> tuple[str, ...]:
    """Return ``<metric>_mean`` / ``<metric>_std`` summary column names."""

    return tuple(
        f"{name}_{statistic}"
        for name in METRIC_NAMES
        for statistic in ("mean", "std")
    )


def metric_summary_csv_values(summary: MetricsSummary) -> dict[str, str]:
    """Return serialized mean/std CSV cells for every metric in ``summary``."""

    row: dict[str, str] = {}
    for name in METRIC_NAMES:
        metric_summary = getattr(summary, name)
        row[f"{name}_mean"] = csv_float(metric_summary.mean)
        row[f"{name}_std"] = csv_float(metric_summary.std)
    return row
