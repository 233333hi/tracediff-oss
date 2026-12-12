# TraceDiff OSS v1.0.0: Offline Agent Trajectory & Tool-Call CI Regression Diff Engine

![TraceDiff Banner](docs/assets/tracediff-github-og-1280x640.png)

**Diff baseline vs candidate AI agent traces (`JSONL` & OpenTelemetry GenAI spans) locally in CI to catch tool-retry loops, unauthorized shell calls, token-cost spikes, and p95 latency regressions — 100% pure Python stdlib with zero cloud uploads.**

Agent changes often pass unit checks while silently entering 4x retry loops, invoking disallowed shell tools, or doubling per-run token bills. TraceDiff OSS computes exact LCS tool-sequence edit distance (`added`/`removed`/`reordered`), enforces `--allow-tools` and configurable token/latency caps at **2.9M+ spans/sec**, and returns deterministic CI exit codes (`0` PASS / `1` REGRESSION).

- **Try Live in Browser (Zero Install):** [TraceDiff Live Sandbox](https://caliperdev.site/playgrounds/tracediff_live_sandbox.html)
- **AI Developer Tools Portal:** [CaliperDev DevTools (`caliperdev.site/devtools.html`)](https://caliperdev.site/devtools.html)
- **Pro Edition Checkout (itch.io):** [https://lllooo165.itch.io/tracediff-pro](https://lllooo165.itch.io/tracediff-pro)

## Core Capabilities (Pure Python Stdlib, 0 External Deps)

1. **Exact LCS Tool-Sequence Diff**: Computes exact `lcs_length`, `edit_distance`, `added_calls`, `removed_calls`, and `reordered_calls` across standard JSONL and OpenTelemetry GenAI spans.
2. **Retry-Loop Thrashing & Tool Allowlist Gates**: Flags `>= 3` consecutive identical `(tool, args_hash)` loops (`RETRY_LOOP_THRASHING`) and blocks disallowed tool calls (`UNAUTHORIZED_TOOL_CALL`).
3. **Token-Spend & p95 Latency Thresholds**: Enforces `--max-token-delta-pct` and `--max-latency-delta-pct` with 8-model monthly cost delta projections.

## 30-Second Quickstart

```bash
pip install -e .

# 1. Verify retry-loop, allowlist & OpenTelemetry GenAI span oracles (< 100 ms)
python -m tracediff_oss.cli self-test

# 2. Diff baseline vs candidate traces in CI
python -m tracediff_oss.cli diff baseline_trace.jsonl candidate_trace.jsonl --allow-tools search_repo,read_file,edit_patch,run_pytest --max-token-delta-pct 25
```

## MIT Core vs TraceDiff Pro v1.0.0

![TraceDiff Pro Feature Card](docs/assets/tracediff-feature-1200x675.png)

| Capability | TraceDiff OSS v1.0.0 (MIT, Free) | TraceDiff Pro v1.0.0 (`$29` Indie / `$69` Team / `$179` Org) |
|---|:---:|:---:|
| LCS Trajectory Diff, Retry-Loop Detector, Allowlist & OTel GenAI Support | Included | Included |
| Printable Light/Dark HTML Trajectory Diff Scorecard (`--html-out`, 0 CDNs) | No | **Included (`tracediff.report`)** |
| JSON Artifact Export, Built-In Presets & `benchmark` CLI | No | **Included** |
| Offline `TRDF` Ed25519 Commercial License (`1 / 5 / Unlimited` seats, 14-day refund) | MIT | **Included** |

- **Direct Checkout (itch.io, $29 Indie / $69 Team / $179 Org):** [https://lllooo165.itch.io/tracediff-pro](https://lllooo165.itch.io/tracediff-pro)
- **AI DevTools Hub:** [https://caliperdev.site/devtools.html](https://caliperdev.site/devtools.html)

## License

MIT License (see [LICENSE](LICENSE)).
