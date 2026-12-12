"""TraceDiff OSS v1.0.0 (MIT Core) — Offline Agent Trajectory & Tool-Call CI Regression Diff Engine."""

from __future__ import annotations

from .core import (
    MODEL_RATES,
    SANDBOX_PRESETS,
    RegressionFinding,
    TraceDiffReport,
    TraceSpan,
    __version__,
    audit_preset,
    build_demo_preset,
    diff_traces,
    parse_jsonl_spans,
)

__all__ = [
    "__version__",
    "MODEL_RATES",
    "SANDBOX_PRESETS",
    "TraceSpan",
    "RegressionFinding",
    "TraceDiffReport",
    "parse_jsonl_spans",
    "diff_traces",
    "build_demo_preset",
    "audit_preset",
]
