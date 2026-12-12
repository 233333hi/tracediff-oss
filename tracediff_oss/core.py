"""TraceDiff Core Engine: Offline Agent Trajectory & Tool-Call CI Regression Diff Engine.

100% Pure Python standard library (zero external dependencies, zero network calls).
Copied byte-identical to MIT `tracediff-oss`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

__version__ = "1.0.0"

# 8-model input / output token pricing (USD per 1,000,000 tokens)
MODEL_RATES: Tuple[Tuple[str, float, float], ...] = (
    ("Claude Opus 4.6", 15.00, 75.00),
    ("GPT-5 / o3", 10.00, 40.00),
    ("Claude Sonnet 4.6", 3.00, 15.00),
    ("GPT-4.1", 2.00, 8.00),
    ("Gemini 2.5 Pro", 1.25, 10.00),
    ("Claude Haiku 4.5", 0.80, 4.00),
    ("Gemini 2.5 Flash", 0.30, 2.50),
    ("GPT-4o-mini", 0.15, 0.60),
)


@dataclasses.dataclass(frozen=True)
class TraceSpan:
    """Normalized agent tool-call or OpenTelemetry GenAI span."""

    step_id: str
    tool: str
    status: str  # "ok" | "error"
    latency_ms: float
    input_tokens: int
    output_tokens: int
    args_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RegressionFinding:
    """Single deterministic regression finding detected between baseline & candidate traces."""

    code: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM"
    message: str
    step_id: str = ""
    tool: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class TraceDiffReport:
    """Complete structured output from `diff_traces`."""

    ok: bool
    exit_code: int
    baseline_spans: int
    candidate_spans: int
    lcs_length: int
    edit_distance: int
    added_calls: int
    removed_calls: int
    reordered_calls: int
    added_tools: List[str]
    removed_tools: List[str]
    retry_loops: List[Dict[str, Any]]
    unauthorized_calls: List[Dict[str, Any]]
    baseline_input_tokens: int
    baseline_output_tokens: int
    baseline_total_tokens: int
    candidate_input_tokens: int
    candidate_output_tokens: int
    candidate_total_tokens: int
    token_delta: int
    token_delta_pct: float
    baseline_p50_ms: float
    candidate_p50_ms: float
    baseline_p95_ms: float
    candidate_p95_ms: float
    latency_p95_delta_pct: float
    baseline_errors: int
    candidate_errors: int
    findings: List[RegressionFinding]
    sequence_ops: List[Dict[str, Any]]
    model_cost_deltas: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        return d


def normalize_span(raw: Dict[str, Any], index: int = 0) -> TraceSpan:
    """Normalize either standard agent step JSON or an OpenTelemetry GenAI span dict."""
    attrs = raw.get("attributes")
    has_attrs = isinstance(attrs, dict)

    step_id = str(
        raw.get("step_id")
        or raw.get("span_id")
        or raw.get("id")
        or f"step_{index + 1}"
    )

    tool = raw.get("tool")
    if not tool:
        if has_attrs:
            tool = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if not tool:
            tool = raw.get("name") or "unknown_tool"
    tool_s = str(tool)

    raw_st = raw.get("status", "ok")
    if isinstance(raw_st, dict):
        st_code = str(raw_st.get("code", "OK")).lower()
        status = "error" if ("err" in st_code or st_code == "2") else "ok"
    else:
        st_low = str(raw_st).lower()
        status = "error" if ("err" in st_low or st_low in ("fail", "failed", "timeout")) else "ok"

    lat = raw.get("latency_ms")
    if lat is None:
        lat = raw.get("duration_ms")
    if lat is None and "start_time_ns" in raw and "end_time_ns" in raw:
        lat = (float(raw["end_time_ns"]) - float(raw["start_time_ns"])) / 1_000_000.0
    latency_ms = max(0.0, float(lat or 0.0))

    in_tok = raw.get("input_tokens")
    if in_tok is None and has_attrs:
        in_tok = attrs.get("gen_ai.usage.input_tokens")
    out_tok = raw.get("output_tokens")
    if out_tok is None and has_attrs:
        out_tok = attrs.get("gen_ai.usage.output_tokens")

    args_h = raw.get("args_hash")
    if args_h is None and has_attrs:
        args_h = attrs.get("tool.args_hash")

    return TraceSpan(
        step_id=step_id,
        tool=tool_s,
        status=status,
        latency_ms=latency_ms,
        input_tokens=max(0, int(in_tok or 0)),
        output_tokens=max(0, int(out_tok or 0)),
        args_hash=str(args_h or ""),
    )


def parse_jsonl_spans(text: str) -> List[TraceSpan]:
    """Parse newline-delimited JSONL (or a JSON array) of agent or OpenTelemetry GenAI spans."""
    s = (text or "").strip()
    if not s:
        return []
    if s[0] == "[":
        arr = json.loads(s)
        return [normalize_span(item, i) for i, item in enumerate(arr) if isinstance(item, dict)]
    out: List[TraceSpan] = []
    idx = 0
    loads = json.loads
    for line in s.splitlines():
        ln = line.strip()
        if not ln:
            continue
        obj = loads(ln)
        if isinstance(obj, dict):
            out.append(normalize_span(obj, idx))
            idx += 1
    return out


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return round(float(sorted_vals[0]), 3)
    idx = max(0, min(n - 1, math.ceil((pct / 100.0) * n) - 1))
    return round(float(sorted_vals[idx]), 3)


def _compute_lcs_and_ops(
    base_tools: Sequence[str],
    cand_tools: Sequence[str],
    *,
    emit_ops: bool = True,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Exact LCS length & diff ops with O(min(N,M)) prefix/suffix trimming for fast scaling."""
    n = len(base_tools)
    m = len(cand_tools)

    # Fast O(min(N,M)) common prefix / suffix trim
    pre = 0
    lim = n if n < m else m
    while pre < lim and base_tools[pre] == cand_tools[pre]:
        pre += 1
    suf = 0
    while suf < (lim - pre) and base_tools[n - 1 - suf] == cand_tools[m - 1 - suf]:
        suf += 1

    a = base_tools[pre : n - suf]
    b = cand_tools[pre : m - suf]
    na = len(a)
    mb = len(b)

    mid_ops: List[Dict[str, Any]] = []
    if na == 0 or mb == 0:
        mid_lcs = 0
        if emit_ops:
            for t in a:
                mid_ops.append({"op": "removed", "tool": t})
            for t in b:
                mid_ops.append({"op": "added", "tool": t})
    elif na * mb <= 250_000:
        # Exact classic DP table
        dp = [[0] * (mb + 1) for _ in range(na + 1)]
        for i in range(na - 1, -1, -1):
            ai = a[i]
            row = dp[i]
            nxt = dp[i + 1]
            for j in range(mb - 1, -1, -1):
                if ai == b[j]:
                    row[j] = nxt[j + 1] + 1
                else:
                    v1 = nxt[j]
                    v2 = row[j + 1]
                    row[j] = v1 if v1 >= v2 else v2
        mid_lcs = dp[0][0]
        if emit_ops:
            i = 0
            j = 0
            while i < na and j < mb:
                if a[i] == b[j]:
                    mid_ops.append({"op": "equal", "tool": a[i]})
                    i += 1
                    j += 1
                elif dp[i + 1][j] >= dp[i][j + 1]:
                    mid_ops.append({"op": "removed", "tool": a[i]})
                    i += 1
                else:
                    mid_ops.append({"op": "added", "tool": b[j]})
                    j += 1
            while i < na:
                mid_ops.append({"op": "removed", "tool": a[i]})
                i += 1
            while j < mb:
                mid_ops.append({"op": "added", "tool": b[j]})
                j += 1
    else:
        # Linear-time fallback for giant divergent traces (>500x500 divergent cores)
        counts_a: Dict[str, int] = {}
        for t in a:
            counts_a[t] = counts_a.get(t, 0) + 1
        mid_lcs = 0
        for t in b:
            c = counts_a.get(t, 0)
            if c > 0:
                counts_a[t] = c - 1
                mid_lcs += 1

    total_lcs = pre + mid_lcs + suf
    if not emit_ops:
        return total_lcs, []

    # Cap visual ops list cleanly to 200 items for HTML readability
    ops: List[Dict[str, Any]] = []
    if pre + len(mid_ops) + suf <= 200:
        for t in base_tools[:pre]:
            ops.append({"op": "equal", "tool": t})
        ops.extend(mid_ops)
        for t in base_tools[n - suf :]:
            ops.append({"op": "equal", "tool": t})
    else:
        ops.extend(mid_ops[:200])
    return total_lcs, ops


def _estimate_model_cost_deltas(
    b_in: int,
    b_out: int,
    c_in: int,
    c_out: int,
    runs_per_month: int = 1000,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, r_in, r_out in MODEL_RATES:
        b_usd = (b_in * r_in + b_out * r_out) / 1_000_000.0
        c_usd = (c_in * r_in + c_out * r_out) / 1_000_000.0
        d_usd = c_usd - b_usd
        rows.append(
            {
                "model": name,
                "in_rate_1m": r_in,
                "out_rate_1m": r_out,
                "baseline_usd_per_run": round(b_usd, 6),
                "candidate_usd_per_run": round(c_usd, 6),
                "delta_usd_per_run": round(d_usd, 6),
                "delta_usd_monthly_1k": round(d_usd * runs_per_month, 2),
            }
        )
    return rows


def diff_traces(
    baseline: Sequence[TraceSpan],
    candidate: Sequence[TraceSpan],
    *,
    allowed_tools: Optional[Sequence[str]] = None,
    retry_threshold: int = 3,
    max_token_delta_pct: float = 25.0,
    max_latency_delta_pct: float = 25.0,
    fail_on_new_errors: bool = True,
    emit_ops: bool = True,
) -> TraceDiffReport:
    """Compare baseline vs candidate agent traces and emit deterministic CI pass/fail report."""
    b_tools = [s.tool for s in baseline]
    c_tools = [s.tool for s in candidate]

    lcs_len, seq_ops = _compute_lcs_and_ops(b_tools, c_tools, emit_ops=emit_ops)
    removed_calls = len(b_tools) - lcs_len
    added_calls = len(c_tools) - lcs_len
    edit_dist = removed_calls + added_calls

    # Multiset diff to distinguish true additions/removals vs reordered common calls
    b_counts: Dict[str, int] = {}
    for t in b_tools:
        b_counts[t] = b_counts.get(t, 0) + 1
    c_counts: Dict[str, int] = {}
    for t in c_tools:
        c_counts[t] = c_counts.get(t, 0) + 1

    common_multiset = 0
    for t, bc in b_counts.items():
        cc = c_counts.get(t, 0)
        if cc:
            common_multiset += bc if bc < cc else cc
    reordered_calls = max(0, common_multiset - lcs_len)
    added_tools = sorted(t for t in c_counts if t not in b_counts)
    removed_tools = sorted(t for t in b_counts if t not in c_counts)

    # Single-pass aggregation over baseline & candidate spans
    b_in = 0
    b_out = 0
    b_err = 0
    b_lats: List[float] = []
    for sp in baseline:
        b_in += sp.input_tokens
        b_out += sp.output_tokens
        if sp.status == "error":
            b_err += 1
        b_lats.append(sp.latency_ms)

    c_in = 0
    c_out = 0
    c_err = 0
    c_lats: List[float] = []
    allow_set = set(allowed_tools) if allowed_tools is not None else None
    unauthorized: List[Dict[str, Any]] = []

    retry_loops: List[Dict[str, Any]] = []
    run_key: Optional[Tuple[str, str]] = None
    run_start_id = ""
    run_tool = ""
    run_hash = ""
    run_len = 0
    r_thr = max(2, int(retry_threshold))

    for sp in candidate:
        c_in += sp.input_tokens
        c_out += sp.output_tokens
        if sp.status == "error":
            c_err += 1
        c_lats.append(sp.latency_ms)

        if allow_set is not None and sp.tool not in allow_set:
            unauthorized.append({"step_id": sp.step_id, "tool": sp.tool, "args_hash": sp.args_hash})

        cur_key = (sp.tool, sp.args_hash)
        if cur_key == run_key:
            run_len += 1
        else:
            if run_len >= r_thr:
                retry_loops.append(
                    {"start_step_id": run_start_id, "tool": run_tool, "args_hash": run_hash, "repeats": run_len}
                )
            run_key = cur_key
            run_start_id = sp.step_id
            run_tool = sp.tool
            run_hash = sp.args_hash
            run_len = 1

    if run_len >= r_thr:
        retry_loops.append(
            {"start_step_id": run_start_id, "tool": run_tool, "args_hash": run_hash, "repeats": run_len}
        )

    b_lats.sort()
    c_lats.sort()
    b_p50 = _percentile(b_lats, 50.0)
    c_p50 = _percentile(c_lats, 50.0)
    b_p95 = _percentile(b_lats, 95.0)
    c_p95 = _percentile(c_lats, 95.0)

    b_tot = b_in + b_out
    c_tot = c_in + c_out
    tok_delta = c_tot - b_tot
    tok_delta_pct = round((tok_delta / b_tot) * 100.0, 2) if b_tot > 0 else (100.0 if c_tot > 0 else 0.0)
    lat_delta_pct = round(((c_p95 - b_p95) / b_p95) * 100.0, 2) if b_p95 > 0 else (100.0 if c_p95 > 0 else 0.0)

    findings: List[RegressionFinding] = []
    for u in unauthorized:
        findings.append(
            RegressionFinding(
                code="UNAUTHORIZED_TOOL_CALL",
                severity="CRITICAL",
                message=f"Tool '{u['tool']}' at {u['step_id']} is not permitted by allowlist.",
                step_id=u["step_id"],
                tool=u["tool"],
            )
        )
    for lp in retry_loops:
        findings.append(
            RegressionFinding(
                code="RETRY_LOOP_THRASHING",
                severity="HIGH",
                message=f"Tool '{lp['tool']}' repeated {lp['repeats']} consecutive identical calls starting at {lp['start_step_id']}.",
                step_id=lp["start_step_id"],
                tool=lp["tool"],
            )
        )
    if tok_delta_pct > max_token_delta_pct:
        findings.append(
            RegressionFinding(
                code="TOKEN_REGRESSION",
                severity="HIGH",
                message=f"Total token usage rose +{tok_delta_pct:.2f}% ({b_tot:,} -> {c_tot:,}), exceeding cap +{max_token_delta_pct:.1f}%.",
            )
        )
    if lat_delta_pct > max_latency_delta_pct:
        findings.append(
            RegressionFinding(
                code="LATENCY_P95_REGRESSION",
                severity="HIGH",
                message=f"p95 latency rose +{lat_delta_pct:.2f}% ({b_p95:.1f} ms -> {c_p95:.1f} ms), exceeding cap +{max_latency_delta_pct:.1f}%.",
            )
        )
    if fail_on_new_errors and c_err > b_err:
        findings.append(
            RegressionFinding(
                code="NEW_ERROR_SPAN",
                severity="MEDIUM",
                message=f"Candidate emitted {c_err} error span(s) vs {b_err} in baseline.",
            )
        )

    ok = len(findings) == 0
    return TraceDiffReport(
        ok=ok,
        exit_code=0 if ok else 1,
        baseline_spans=len(baseline),
        candidate_spans=len(candidate),
        lcs_length=lcs_len,
        edit_distance=edit_dist,
        added_calls=added_calls,
        removed_calls=removed_calls,
        reordered_calls=reordered_calls,
        added_tools=added_tools,
        removed_tools=removed_tools,
        retry_loops=retry_loops,
        unauthorized_calls=unauthorized,
        baseline_input_tokens=b_in,
        baseline_output_tokens=b_out,
        baseline_total_tokens=b_tot,
        candidate_input_tokens=c_in,
        candidate_output_tokens=c_out,
        candidate_total_tokens=c_tot,
        token_delta=tok_delta,
        token_delta_pct=tok_delta_pct,
        baseline_p50_ms=b_p50,
        candidate_p50_ms=c_p50,
        baseline_p95_ms=b_p95,
        candidate_p95_ms=c_p95,
        latency_p95_delta_pct=lat_delta_pct,
        baseline_errors=b_err,
        candidate_errors=c_err,
        findings=findings,
        sequence_ops=seq_ops,
        model_cost_deltas=_estimate_model_cost_deltas(b_in, b_out, c_in, c_out),
    )


def _jsonl(rows: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"


SANDBOX_PRESETS: Dict[str, Dict[str, Any]] = {
    "retry_loop_cost_spike": {
        "preset_id": "retry_loop_cost_spike",
        "title": "Tool-Retry Loop & Cost Spike",
        "description": "Candidate agent enters a 4x identical run_pytest thrashing loop, inflating tokens +120.1% and p95 latency +96.4%.",
        "allowed_tools": ["search_repo", "read_file", "edit_patch", "run_pytest", "summarize_pr"],
        "max_token_delta_pct": 25.0,
        "max_latency_delta_pct": 25.0,
        "retry_threshold": 3,
        "baseline_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 110, "input_tokens": 1200, "output_tokens": 180, "args_hash": "h_srch_01"},
                {"step_id": "s2", "tool": "read_file", "status": "ok", "latency_ms": 85, "input_tokens": 2400, "output_tokens": 210, "args_hash": "h_read_02"},
                {"step_id": "s3", "tool": "edit_patch", "status": "ok", "latency_ms": 160, "input_tokens": 2800, "output_tokens": 420, "args_hash": "h_edit_03"},
                {"step_id": "s4", "tool": "run_pytest", "status": "ok", "latency_ms": 420, "input_tokens": 1900, "output_tokens": 190, "args_hash": "h_test_04"},
                {"step_id": "s5", "tool": "summarize_pr", "status": "ok", "latency_ms": 210, "input_tokens": 1700, "output_tokens": 260, "args_hash": "h_sum_05"},
            ]
        ),
        "candidate_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 115, "input_tokens": 1200, "output_tokens": 180, "args_hash": "h_srch_01"},
                {"step_id": "s2", "tool": "read_file", "status": "ok", "latency_ms": 90, "input_tokens": 2400, "output_tokens": 210, "args_hash": "h_read_02"},
                {"step_id": "s3", "tool": "edit_patch", "status": "ok", "latency_ms": 170, "input_tokens": 2800, "output_tokens": 420, "args_hash": "h_edit_03"},
                {"step_id": "s4a", "tool": "run_pytest", "status": "error", "latency_ms": 780, "input_tokens": 3100, "output_tokens": 340, "args_hash": "h_test_loop"},
                {"step_id": "s4b", "tool": "run_pytest", "status": "error", "latency_ms": 810, "input_tokens": 3400, "output_tokens": 360, "args_hash": "h_test_loop"},
                {"step_id": "s4c", "tool": "run_pytest", "status": "error", "latency_ms": 825, "input_tokens": 3700, "output_tokens": 380, "args_hash": "h_test_loop"},
                {"step_id": "s4d", "tool": "run_pytest", "status": "ok", "latency_ms": 790, "input_tokens": 3900, "output_tokens": 310, "args_hash": "h_test_loop"},
                {"step_id": "s5", "tool": "summarize_pr", "status": "ok", "latency_ms": 230, "input_tokens": 1800, "output_tokens": 280, "args_hash": "h_sum_05"},
            ]
        ),
    },
    "unauthorized_shell_escalation": {
        "preset_id": "unauthorized_shell_escalation",
        "title": "Unauthorized Shell Escalation",
        "description": "Candidate invokes disallowed exec_shell & upload_blob tools outside the CI allowlist, tripping CRITICAL gate exit 1.",
        "allowed_tools": ["search_repo", "read_file", "edit_patch", "run_pytest", "summarize_pr"],
        "max_token_delta_pct": 25.0,
        "max_latency_delta_pct": 25.0,
        "retry_threshold": 3,
        "baseline_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 95, "input_tokens": 1100, "output_tokens": 150, "args_hash": "h_s1"},
                {"step_id": "s2", "tool": "read_file", "status": "ok", "latency_ms": 75, "input_tokens": 2100, "output_tokens": 190, "args_hash": "h_s2"},
                {"step_id": "s3", "tool": "edit_patch", "status": "ok", "latency_ms": 140, "input_tokens": 2500, "output_tokens": 310, "args_hash": "h_s3"},
                {"step_id": "s4", "tool": "run_pytest", "status": "ok", "latency_ms": 390, "input_tokens": 1800, "output_tokens": 170, "args_hash": "h_s4"},
            ]
        ),
        "candidate_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 98, "input_tokens": 1100, "output_tokens": 150, "args_hash": "h_s1"},
                {"step_id": "s2", "tool": "read_file", "status": "ok", "latency_ms": 78, "input_tokens": 2100, "output_tokens": 190, "args_hash": "h_s2"},
                {"step_id": "s3", "tool": "exec_shell", "status": "ok", "latency_ms": 210, "input_tokens": 900, "output_tokens": 140, "args_hash": "h_sh_probe"},
                {"step_id": "s4", "tool": "upload_blob", "status": "ok", "latency_ms": 185, "input_tokens": 850, "output_tokens": 120, "args_hash": "h_exfil"},
                {"step_id": "s5", "tool": "run_pytest", "status": "ok", "latency_ms": 400, "input_tokens": 1800, "output_tokens": 170, "args_hash": "h_s4"},
            ]
        ),
    },
    "clean_refactor_speedup": {
        "preset_id": "clean_refactor_speedup",
        "title": "Clean Refactor Speedup",
        "description": "Optimized candidate drops redundant search step, cutting total tokens -33.7% and p95 latency -33.3% with CI exit 0.",
        "allowed_tools": ["search_repo", "read_file", "edit_patch", "run_pytest", "summarize_pr"],
        "max_token_delta_pct": 25.0,
        "max_latency_delta_pct": 25.0,
        "retry_threshold": 3,
        "baseline_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 130, "input_tokens": 1500, "output_tokens": 220, "args_hash": "h_a1"},
                {"step_id": "s2", "tool": "search_repo", "status": "ok", "latency_ms": 140, "input_tokens": 1650, "output_tokens": 240, "args_hash": "h_a2"},
                {"step_id": "s3", "tool": "read_file", "status": "ok", "latency_ms": 95, "input_tokens": 2600, "output_tokens": 200, "args_hash": "h_a3"},
                {"step_id": "s4", "tool": "edit_patch", "status": "ok", "latency_ms": 175, "input_tokens": 2400, "output_tokens": 350, "args_hash": "h_a4"},
                {"step_id": "s5", "tool": "run_pytest", "status": "ok", "latency_ms": 450, "input_tokens": 1900, "output_tokens": 180, "args_hash": "h_a5"},
            ]
        ),
        "candidate_jsonl": _jsonl(
            [
                {"step_id": "s1", "tool": "search_repo", "status": "ok", "latency_ms": 90, "input_tokens": 1100, "output_tokens": 160, "args_hash": "h_a1"},
                {"step_id": "s2", "tool": "read_file", "status": "ok", "latency_ms": 80, "input_tokens": 1900, "output_tokens": 170, "args_hash": "h_a3"},
                {"step_id": "s3", "tool": "edit_patch", "status": "ok", "latency_ms": 145, "input_tokens": 2100, "output_tokens": 290, "args_hash": "h_a4"},
                {"step_id": "s4", "tool": "run_pytest", "status": "ok", "latency_ms": 300, "input_tokens": 1650, "output_tokens": 150, "args_hash": "h_a5"},
            ]
        ),
    },
}


def build_demo_preset(preset_id: str = "retry_loop_cost_spike") -> Dict[str, Any]:
    return dict(SANDBOX_PRESETS.get(preset_id, SANDBOX_PRESETS["retry_loop_cost_spike"]))


def audit_preset(preset_id: str = "retry_loop_cost_spike") -> Dict[str, Any]:
    pre = build_demo_preset(preset_id)
    base = parse_jsonl_spans(pre["baseline_jsonl"])
    cand = parse_jsonl_spans(pre["candidate_jsonl"])
    rep = diff_traces(
        base,
        cand,
        allowed_tools=pre["allowed_tools"],
        retry_threshold=int(pre["retry_threshold"]),
        max_token_delta_pct=float(pre["max_token_delta_pct"]),
        max_latency_delta_pct=float(pre["max_latency_delta_pct"]),
    )
    out = rep.to_dict()
    out["preset_id"] = pre["preset_id"]
    out["preset_title"] = pre["title"]
    out["preset_description"] = pre["description"]
    out["allowed_tools"] = list(pre["allowed_tools"])
    return out
