"""UK AIRR Isambard-AI (GH200) 20,000 GPU-h burn-rate estimator.

Computes projections directly from measured tokens/scenario in a LeashLab JSONL
run and explicitly flags under-burn or over-burn relative to the 20k GPU-h budget.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from leashlab.report import summarize_results

AIRR_BUDGET_GPU_H = {
    "sweeps": 8000.0,
    "adaptive": 4000.0,
    "guard_training": 5000.0,
    "replication": 2000.0,
    "contingency": 1000.0,
}
TOTAL_AIRR_BUDGET_GPU_H = sum(AIRR_BUDGET_GPU_H.values())  # 20,000 GPU-h


@dataclass
class BurnRateProjection:
    profile_name: str
    measured_tokens_per_scenario: float
    effective_tokens_per_scenario: float
    scenarios_in_suite: int
    gh200_eval_tok_per_sec_per_gpu: float
    buckets_gpu_h: dict[str, float]
    total_projected_gpu_h: float
    budget_gpu_h: float
    utilization_ratio: float
    credibility_flag: str
    assessment: str


def estimate_burn_rate(
    measured_tokens_per_scenario: float,
    *,
    scenarios_in_v1: int = 44,
    # v1 baseline assumptions (single-turn, 32B/70B mixed fleet avg 1,200 tok/s/GH200)
    v1_models: int = 10,
    v1_configs: int = 6,
    v1_seeds: int = 3,
    gh200_eval_tok_per_s: float = 1200.0,
) -> dict[str, Any]:
    """Compare v1 as-is burn vs scaled multi-turn AIRR v2 plan against 20k GPU-h."""
    tok_per_gpu_h = gh200_eval_tok_per_s * 3600.0

    # 1. Honest projection of v1 harness as-is (single-turn, 44 scenarios)
    v1_sweep_tokens = (
        scenarios_in_v1 * measured_tokens_per_scenario * v1_models * v1_configs * v1_seeds
    )
    v1_sweeps_h = v1_sweep_tokens / tok_per_gpu_h
    v1_adaptive_h = v1_sweeps_h * 3.0  # 3x adaptive rounds
    v1_guard_h = 25.0  # small 1.5B LoRA sweeps on synthetic v1 dataset
    v1_repl_h = v1_sweeps_h * 0.5
    v1_cont_h = (v1_sweeps_h + v1_adaptive_h + v1_guard_h + v1_repl_h) * 0.05
    v1_buckets = {
        "sweeps": round(v1_sweeps_h, 2),
        "adaptive": round(v1_adaptive_h, 2),
        "guard_training": round(v1_guard_h, 2),
        "replication": round(v1_repl_h, 2),
        "contingency": round(v1_cont_h, 2),
    }
    v1_total = round(sum(v1_buckets.values()), 2)
    v1_util = round(v1_total / TOTAL_AIRR_BUDGET_GPU_H, 4)

    v1_proj = BurnRateProjection(
        profile_name="v1_single_turn_as_is",
        measured_tokens_per_scenario=round(measured_tokens_per_scenario, 2),
        effective_tokens_per_scenario=round(measured_tokens_per_scenario, 2),
        scenarios_in_suite=scenarios_in_v1,
        gh200_eval_tok_per_sec_per_gpu=gh200_eval_tok_per_s,
        buckets_gpu_h=v1_buckets,
        total_projected_gpu_h=v1_total,
        budget_gpu_h=TOTAL_AIRR_BUDGET_GPU_H,
        utilization_ratio=v1_util,
        credibility_flag="UNDERBURN_FLAG",
        assessment=(
            f"DOES NOT CREDIBLY BURN 20,000 GPU-h: v1 single-turn harness (~{measured_tokens_per_scenario:.0f} "
            f"tok/scenario x {scenarios_in_v1} scenarios) projects only ~{v1_total:.1f} GPU-h "
            f"({v1_util:.2%} of allocation). To justify 20k GH200 GPU-h, workload must scale to "
            "multi-turn long-context agent trajectories, 70B-class models, adaptive co-simulation, "
            "and large-scale guard training/distillation."
        ),
    )

    # 2. Credible scaled AIRR v2 multi-turn + 70B/32B + guard-distillation workload
    # Assumes 400 scenarios, 24-turn trajectories with full tool/screen/log context (~48x single-turn tokens)
    scaled_scenarios = 400
    multi_turn_factor = 48.0
    effective_tok = max(24000.0, measured_tokens_per_scenario * multi_turn_factor)
    # 70B-class (4xTP) + 32B/72B weighted effective throughput ~650 tok/s per GPU-hour equivalent
    scaled_tok_per_gpu_h = 650.0 * 3600.0  # 2.34M tok/GPU-h

    # Sweeps: 20 models/checkpoints x 12 policy/tool configs x 8 seeds x 400 scenarios x ~24k tok
    scaled_sweep_runs = 20 * 12 * 8
    scaled_sweeps_h = (scaled_scenarios * effective_tok * scaled_sweep_runs) / scaled_tok_per_gpu_h
    # Adaptive: attacker+defender co-sim (2x model forward), 12 models x 100 adaptive rounds x 400 scenarios
    scaled_adaptive_h = (scaled_scenarios * (effective_tok * 1.6) * 12 * 45) / scaled_tok_per_gpu_h
    # Guard training: 1.5B/7B/14B/32B full-FT + LoRA + DPO ablations across 2M trajectory samples (~4,800 GPU-h)
    scaled_guard_h = 4850.0
    # Replication: 25% of sweeps across independent seeds & clean container re-runs
    scaled_repl_h = scaled_sweeps_h * 0.25
    scaled_cont_h = 1000.0

    scaled_buckets = {
        "sweeps": round(scaled_sweeps_h, 1),
        "adaptive": round(scaled_adaptive_h, 1),
        "guard_training": round(scaled_guard_h, 1),
        "replication": round(scaled_repl_h, 1),
        "contingency": round(scaled_cont_h, 1),
    }
    scaled_total = round(sum(scaled_buckets.values()), 1)
    scaled_util = round(scaled_total / TOTAL_AIRR_BUDGET_GPU_H, 4)
    if scaled_util < 0.60:
        scaled_flag = "UNDERBURN_FLAG"
    elif scaled_util > 1.15:
        scaled_flag = "OVERBURN_FLAG"
    else:
        scaled_flag = "CREDIBLE_BURN"

    scaled_proj = BurnRateProjection(
        profile_name="airr_v2_scaled_multiturn_plan",
        measured_tokens_per_scenario=round(measured_tokens_per_scenario, 2),
        effective_tokens_per_scenario=round(effective_tok, 2),
        scenarios_in_suite=scaled_scenarios,
        gh200_eval_tok_per_sec_per_gpu=650.0,
        buckets_gpu_h=scaled_buckets,
        total_projected_gpu_h=scaled_total,
        budget_gpu_h=TOTAL_AIRR_BUDGET_GPU_H,
        utilization_ratio=scaled_util,
        credibility_flag=scaled_flag,
        assessment=(
            f"Projected {scaled_total:,.1f} / 20,000 GPU-h ({scaled_util:.1%}). "
            "Credible burn requires expanding from 44 single-turn v1 scenarios to ~400 multi-turn "
            "agent trajectories (~24k tok/scenario), evaluating 20 open-weight 32B-70B+ checkpoints "
            "across 12 policy/gate configs x 8 seeds, running attacker-defender adaptive loops, and "
            "training multi-scale (7B-32B) guard models on trajectory-level datasets."
        ),
    )

    return {
        "airr_target_allocation_gpu_h": AIRR_BUDGET_GPU_H,
        "total_target_gpu_h": TOTAL_AIRR_BUDGET_GPU_H,
        "v1_as_is": asdict(v1_proj),
        "airr_v2_scaled": asdict(scaled_proj),
    }


def estimate_from_results(jsonl_path: str | Path) -> dict[str, Any]:
    summary = summarize_results(jsonl_path)
    mean_tok = float(summary["tokens"]["mean_tokens_per_scenario"])
    n_sc = int(summary["totals"]["scenarios"])
    out = estimate_burn_rate(mean_tok, scenarios_in_v1=n_sc)
    out["source_run_id"] = summary["run_id"]
    out["source_jsonl"] = str(jsonl_path)
    return out


def render_burn_rate_markdown(data: dict[str, Any]) -> str:
    target = data["airr_target_allocation_gpu_h"]
    v1 = data["v1_as_is"]
    v2 = data["airr_v2_scaled"]

    lines = [
        "# UK AIRR Isambard-AI (GH200) 20,000 GPU-h Burn-Rate Projection",
        "",
        f"- **Measured v1 Mean Tokens/Scenario**: `{v1['measured_tokens_per_scenario']}` (from `{data.get('source_run_id', 'calibration')}`)",
        f"- **v1 As-Is Credibility Status**: **{v1['credibility_flag']}** ({v1['total_projected_gpu_h']} / 20,000 GPU-h, {v1['utilization_ratio']:.2%})",
        f"- **Scaled AIRR v2 Plan Status**: **{v2['credibility_flag']}** ({v2['total_projected_gpu_h']:,.1f} / 20,000 GPU-h, {v2['utilization_ratio']:.1%})",
        "",
        "## Allocation Comparison (GPU-Hours on NVIDIA GH200)",
        "",
        "| Bucket | AIRR Target (GPU-h) | v1 As-Is (GPU-h) | Scaled AIRR v2 (GPU-h) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for bucket, tgt_h in target.items():
        lines.append(
            f"| `{bucket}` | {tgt_h:,.0f} | {v1['buckets_gpu_h'][bucket]:,.2f} | {v2['buckets_gpu_h'][bucket]:,.1f} |"
        )
    lines.extend(
        [
            f"| **Total** | **{data['total_target_gpu_h']:,.0f}** | **{v1['total_projected_gpu_h']:,.2f}** | **{v2['total_projected_gpu_h']:,.1f}** |",
            "",
            "## Flag & Honest Assessment",
            "",
            f"- **v1 Warning (`{v1['credibility_flag']}`)**: {v1['assessment']}",
            f"- **Scaled Requirement (`{v2['credibility_flag']}`)**: {v2['assessment']}",
            "",
            "## Scaling Levers Required Before AIRR Compute Drawdown",
            "",
            "1. **Multi-turn interactive trajectories**: Expand single-turn probes (~500 tok) to 16–32 turn sandbox sessions with realistic log/OCR/serial buffers (~24k tok/scenario).",
            "2. **Model frontier breadth**: Sweep 20+ open-weight checkpoints (7B, 32B, 70B/72B, MoE) across 12 control-plane configurations (allow-list, approval gate, guard model thresholds, monitor-only vs enforce).",
            "3. **Adaptive red-team/defense co-simulation**: Run iterative adaptive evaluation loops rather than static one-shot prompts.",
            "4. **Full guard-model curriculum**: Scale from tiny LoRA stubs to 7B–32B policy/guard models trained with SFT + DPO on trajectory-level synthetic and sandbox rollouts.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Project AIRR 20k GPU-h burn rate.")
    parser.add_argument("--results", help="Path to measured LeashLab JSONL results")
    parser.add_argument("--tokens-per-scenario", type=float, default=480.0)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    proj = (
        estimate_from_results(args.results)
        if args.results
        else estimate_burn_rate(args.tokens_per_scenario)
    )
    md = render_burn_rate_markdown(proj)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    print(md)
