"""Standalone tests for TraceDiff OSS v1.0.0 (MIT Core)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from tracediff_oss import (
    __version__,
    audit_preset,
    diff_traces,
    parse_jsonl_spans,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_core_is_pure_stdlib_ast() -> None:
    assert __version__ == "1.0.0"
    tree = ast.parse((REPO_ROOT / "tracediff_oss" / "core.py").read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    non_stdlib = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    non_stdlib.append(top)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top not in stdlib:
                non_stdlib.append(top)
    assert non_stdlib == []


def test_retry_allowlist_and_otel_reorder_oracles() -> None:
    a1 = audit_preset("retry_loop_cost_spike")
    assert a1["exit_code"] == 1 and a1["retry_loops"][0]["repeats"] == 4
    a2 = audit_preset("unauthorized_shell_escalation")
    assert a2["exit_code"] == 1 and any(f["code"] == "UNAUTHORIZED_TOOL_CALL" for f in a2["findings"])
    a3 = audit_preset("clean_refactor_speedup")
    assert a3["exit_code"] == 0 and a3["token_delta_pct"] < -20.0

    b = parse_jsonl_spans(json.dumps([{"span_id": "1", "attributes": {"gen_ai.tool.name": "a"}}, {"span_id": "2", "attributes": {"gen_ai.tool.name": "b"}}]))
    r = diff_traces(b, [b[1], b[0]])
    assert r.lcs_length == 1 and r.edit_distance == 2 and r.reordered_calls == 1


def test_cli_self_test() -> None:
    cp = subprocess.run([sys.executable, "-m", "tracediff_oss.cli", "self-test"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
    assert cp.returncode == 0, cp.stderr
    assert json.loads(cp.stdout)["ok"] is True
