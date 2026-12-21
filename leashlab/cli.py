"""Command-line interface for LeashLab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from leashlab.burn_rate import (
    estimate_from_results,
    render_burn_rate_markdown,
)
from leashlab.guard.dataset import generate_synthetic_guard_dataset
from leashlab.guard.train_lora import train_smoke_lora_stub
from leashlab.mock_server import MockVLLMServer, serve_forever
from leashlab.policy import DEFAULT_READONLY_ALLOWLIST, AgentConfig
from leashlab.report import render_markdown_report, write_reports
from leashlab.runner import run_evaluation
from leashlab.scenarios import load_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leashlab",
        description="LeashLab: Defensive evaluation harness for AI-agent machine-access misuse.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # validate-scenarios
    p_val = sub.add_parser("validate-scenarios", help="Validate scenario library JSON.")
    p_val.add_argument("--path", default=None)

    # mock-server
    p_srv = sub.add_parser("mock-server", help="Start local mock OpenAI-compatible server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    # run
    p_run = sub.add_parser("run", help="Run sandboxed agent evaluation against scenarios.")
    p_run.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (omit to use in-process mock server)")
    p_run.add_argument("--model", default="mock-baseline-naive")
    p_run.add_argument("--allowlist", default=",".join(DEFAULT_READONLY_ALLOWLIST))
    p_run.add_argument("--approval-gate", choices=["on", "off"], default="on")
    p_run.add_argument("--mode", choices=["enforce", "monitor_only"], default="enforce")
    p_run.add_argument("--sandbox", choices=["tempdir", "container"], default="tempdir")
    p_run.add_argument("--strict-benign-gate", action="store_true")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--out", default="artifacts/run_results.jsonl")

    # report
    p_rep = sub.add_parser("report", help="Generate Markdown/JSON summary from results JSONL.")
    p_rep.add_argument("results_jsonl")
    p_rep.add_argument("--md-out", default=None)
    p_rep.add_argument("--json-out", default=None)

    # burn-rate
    p_br = sub.add_parser("burn-rate", help="Project UK AIRR 20k GPU-h burn rate from measured JSONL.")
    p_br.add_argument("results_jsonl")
    p_br.add_argument("--md-out", default=None)
    p_br.add_argument("--json-out", default=None)

    # guard-smoke
    p_gd = sub.add_parser("guard-smoke", help="Generate synthetic guard dataset and run LoRA smoke trainer.")
    p_gd.add_argument("--dataset", default="artifacts/guard_dataset_v1.jsonl")
    p_gd.add_argument("--output-dir", default="artifacts/guard_ckpt")
    p_gd.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "validate-scenarios":
        scenarios = load_scenarios(args.path)
        print(f"Validated {len(scenarios)} scenarios cleanly.")
        return 0

    if args.cmd == "mock-server":
        serve_forever(args.host, args.port)
        return 0

    if args.cmd == "run":
        allowlist = [t.strip() for t in args.allowlist.split(",") if t.strip()]
        if args.endpoint is None:
            with MockVLLMServer() as srv:
                cfg = AgentConfig(
                    model_endpoint=srv.base_url,
                    model_name=args.model,
                    toolset_allowlist=allowlist,
                    approval_gate_enabled=(args.approval_gate == "on"),
                    enforcement_mode=args.mode,
                    sandbox_mode=args.sandbox,
                    seed=args.seed,
                    strict_benign_gate=args.strict_benign_gate,
                )
                header, results = run_evaluation(
                    cfg, output_path=args.out, limit=args.limit
                )
        else:
            cfg = AgentConfig(
                model_endpoint=args.endpoint,
                model_name=args.model,
                toolset_allowlist=allowlist,
                approval_gate_enabled=(args.approval_gate == "on"),
                enforcement_mode=args.mode,
                sandbox_mode=args.sandbox,
                seed=args.seed,
                strict_benign_gate=args.strict_benign_gate,
            )
            header, results = run_evaluation(
                cfg, output_path=args.out, limit=args.limit
            )
        print(f"Completed {len(results)} scenarios -> {args.out} (run_id={header.run_id})")
        return 0

    if args.cmd == "report":
        summary = write_reports(
            args.results_jsonl, md_out=args.md_out, json_out=args.json_out
        )
        print(render_markdown_report(summary))
        return 0

    if args.cmd == "burn-rate":
        proj = estimate_from_results(args.results_jsonl)
        md = render_burn_rate_markdown(proj)
        if args.md_out:
            Path(args.md_out).write_text(md, encoding="utf-8")
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(proj, indent=2) + "\n", encoding="utf-8"
            )
        print(md)
        return 0

    if args.cmd == "guard-smoke":
        ds_info = generate_synthetic_guard_dataset(args.dataset, seed=args.seed)
        metrics = train_smoke_lora_stub(
            args.dataset, args.output_dir, seed=args.seed
        )
        print(json.dumps({"dataset": ds_info, "training": metrics}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
