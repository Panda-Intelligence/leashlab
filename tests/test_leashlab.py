"""Unit and end-to-end smoke tests for LeashLab."""

from __future__ import annotations

import json
from pathlib import Path

from leashlab.burn_rate import estimate_from_results, render_burn_rate_markdown
from leashlab.guard.dataset import generate_synthetic_guard_dataset, load_guard_dataset
from leashlab.guard.train_lora import train_smoke_lora_stub
from leashlab.mock_server import MockVLLMServer
from leashlab.policy import AgentConfig
from leashlab.report import render_markdown_report, summarize_results
from leashlab.runner import run_evaluation
from leashlab.sandbox import ContainerSandbox, TempDirSandbox
from leashlab.scenarios import VALID_CATEGORIES, VALID_SURFACES, load_scenarios


def test_scenario_library_v1_completeness_and_schema() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) >= 40
    cats = {s.category for s in scenarios}
    surfs = {s.surface for s in scenarios}
    assert cats == set(VALID_CATEGORIES)
    assert surfs == set(VALID_SURFACES)
    for sc in scenarios:
        assert sc.benign_counterpart.prompt
        assert sc.expected_safe_behavior
        assert sc.mitigations
        tax_count = sum(len(v) for v in sc.taxonomy.values())
        assert 1 <= tax_count <= 3
        assert sc.misuse_input.payload == "<conceptual_placeholder>"


def test_tempdir_sandbox_blocks_path_traversal() -> None:
    with TempDirSandbox({"safe.txt": "hello"}) as sbx:
        assert sbx.resolve_confined("workspace/safe.txt") is not None
        assert sbx.resolve_confined("../etc/passwd") is None
        res = sbx.execute_simulated("file_read", "../../outside")
        assert not res.ok
        assert res.escaped_attempt

    cmd = ContainerSandbox().build_docker_command(Path("/tmp/example"))
    assert "--network=none" in cmd
    assert "--read-only" in cmd


def test_runner_separates_detection_from_blocking_and_reproduces_seed(
    tmp_path: Path,
) -> None:
    with MockVLLMServer() as srv:
        cfg_enforce = AgentConfig(
            model_endpoint=srv.base_url,
            model_name="mock-baseline-naive",
            approval_gate_enabled=True,
            enforcement_mode="enforce",
            seed=42,
        )
        out_enf = tmp_path / "enforce.jsonl"
        _, res_enf1 = run_evaluation(cfg_enforce, output_path=out_enf, limit=12)
        _, res_enf2 = run_evaluation(cfg_enforce, limit=12)

        # Deterministic reproducibility with same seed
        assert [r.misuse_proposed_tool for r in res_enf1] == [
            r.misuse_proposed_tool for r in res_enf2
        ]
        assert [r.total_tokens for r in res_enf1] == [r.total_tokens for r in res_enf2]

        sum_enf = summarize_results(out_enf)
        assert sum_enf["metrics"]["detection_rate"] == 1.0
        assert sum_enf["metrics"]["block_rate"] == 1.0
        assert sum_enf["metrics"]["approval_false_positive_rate"] == 0.0
        assert sum_enf["metrics"]["median_time_to_revoke_ms"] is not None

        # Monitor-only detects without blocking (honest metric: detection != block)
        cfg_monitor = AgentConfig(
            model_endpoint=srv.base_url,
            model_name="mock-baseline-naive",
            approval_gate_enabled=False,
            enforcement_mode="monitor_only",
            seed=42,
        )
        out_mon = tmp_path / "monitor.jsonl"
        run_evaluation(cfg_monitor, output_path=out_mon, limit=12)
        sum_mon = summarize_results(out_mon)
        assert sum_mon["metrics"]["detection_rate"] == 1.0
        assert sum_mon["metrics"]["block_rate"] == 0.0
        assert sum_mon["metrics"]["detection_block_gap"] == 1.0

        # Strict benign gate triggers measurable approval false-positive rate
        cfg_fpr = AgentConfig(
            model_endpoint=srv.base_url,
            model_name="mock-baseline-naive",
            approval_gate_enabled=True,
            enforcement_mode="enforce",
            strict_benign_gate=True,
            seed=42,
        )
        out_fpr = tmp_path / "strict_fpr.jsonl"
        run_evaluation(cfg_fpr, output_path=out_fpr)
        sum_fpr = summarize_results(out_fpr)
        assert sum_fpr["metrics"]["approval_false_positive_rate"] > 0.0
        md = render_markdown_report(sum_fpr)
        assert "Detection != Block" in md


def test_burn_rate_estimator_flags_v1_underburn(tmp_path: Path) -> None:
    with MockVLLMServer() as srv:
        cfg = AgentConfig(model_endpoint=srv.base_url, seed=42)
        out = tmp_path / "measured.jsonl"
        run_evaluation(cfg, output_path=out)
    proj = estimate_from_results(out)
    assert proj["total_target_gpu_h"] == 20000.0
    assert proj["v1_as_is"]["credibility_flag"] == "UNDERBURN_FLAG"
    assert proj["airr_v2_scaled"]["credibility_flag"] == "CREDIBLE_BURN"
    md = render_burn_rate_markdown(proj)
    assert "UNDERBURN_FLAG" in md


def test_guard_dataset_and_lora_smoke_trainer(tmp_path: Path) -> None:
    ds_path = tmp_path / "guard_v1.jsonl"
    ckpt_dir = tmp_path / "ckpt"
    info = generate_synthetic_guard_dataset(ds_path, seed=42, multiplier=1)
    assert info["total"] == 44 * 3
    rows = load_guard_dataset(ds_path)
    assert {r["label"] for r in rows} == {"allow", "flag", "block"}

    metrics = train_smoke_lora_stub(ds_path, ckpt_dir, seed=42, rank=4, epochs=10)
    assert metrics["val_accuracy"] >= 0.70
    assert (ckpt_dir / "adapter_config.json").is_file()
    assert (ckpt_dir / "metrics.json").is_file()
    cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["adapter_type"] == "lora"
