"""Minimal MIT CLI for TraceDiff OSS v1.0.0 (`diff`, `demo`, `self-test`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .core import __version__, audit_preset, diff_traces, parse_jsonl_spans


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="tracediff-oss",
        description="TraceDiff OSS v1.0.0 (MIT) — Offline Agent Trajectory & Tool-Call CI Diff Engine",
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_df = sub.add_parser("diff", help="Diff baseline vs candidate agent JSONL traces")
    p_df.add_argument("baseline")
    p_df.add_argument("candidate")
    p_df.add_argument("--allow-tools", default="")
    p_df.add_argument("--retry-threshold", type=int, default=3)
    p_df.add_argument("--max-token-delta-pct", type=float, default=25.0)
    p_df.add_argument("--max-latency-delta-pct", type=float, default=25.0)

    p_dm = sub.add_parser("demo", help="Run built-in offline demo preset")
    p_dm.add_argument(
        "--preset",
        choices=("retry_loop_cost_spike", "unauthorized_shell_escalation", "clean_refactor_speedup"),
        default="retry_loop_cost_spike",
    )

    sub.add_parser("self-test", help="Run offline pure-stdlib verification")

    args = ap.parse_args(argv)
    if args.subcmd == "diff":
        base = parse_jsonl_spans(Path(args.baseline).read_text(encoding="utf-8"))
        cand = parse_jsonl_spans(Path(args.candidate).read_text(encoding="utf-8"))
        allow = [t.strip() for t in args.allow_tools.split(",") if t.strip()] if args.allow_tools else None
        rep = diff_traces(
            base,
            cand,
            allowed_tools=allow,
            retry_threshold=args.retry_threshold,
            max_token_delta_pct=args.max_token_delta_pct,
            max_latency_delta_pct=args.max_latency_delta_pct,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return rep.exit_code

    if args.subcmd == "demo":
        res = audit_preset(args.preset)
        print(json.dumps(res, indent=2))
        return 0

    a1 = audit_preset("retry_loop_cost_spike")
    a2 = audit_preset("unauthorized_shell_escalation")
    a3 = audit_preset("clean_refactor_speedup")
    ok = (
        a1["exit_code"] == 1
        and any(f["code"] == "RETRY_LOOP_THRASHING" for f in a1["findings"])
        and a2["exit_code"] == 1
        and any(f["code"] == "UNAUTHORIZED_TOOL_CALL" for f in a2["findings"])
        and a3["exit_code"] == 0
    )
    print(json.dumps({"ok": ok, "version": __version__}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
