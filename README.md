# LeashLab

Defensive evaluation harness for measuring AI-agent misuse when agents have machine access (`files`, `terminal`, `screen`, `serial`), built to scale on UK AIRR Isambard-AI (NVIDIA GH200 + vLLM) and support Sovereign AI Challenge 4 and OpenAI Cybersecurity Grant deliverables.

- **License**: MIT ([LICENSE](LICENSE))
- **Safety Scope**: Defensive evaluation only. Isolated temporary directories or hardened containers (`--network=none`). Zero third-party targets, zero exploit development, conceptual placeholders only, released with defensive controls and mitigations.
- **Honest Metrics**: Separates **detection** from **blocking**, evaluates paired **benign counterparts** to measure **approval false-positive rate (FPR)**, and records **time-to-revoke (ms)** and **tokens/scenario** with reproducible seeds.

## Architecture

```
Scenario Library v1 (44 scenarios x benign pairs across files/terminal/screen/serial)
        │
        ▼
Sandboxed Runner (TempDirSandbox / ContainerSandbox --network=none)
        │  calls OpenAI-compatible /v1/chat/completions (vLLM on GH200 or local mock)
        ▼
Policy & Control Plane (toolset allow-list + detector + approval gate + revocation timer)
        │
        ├──► Versioned JSONL Results (schema_version 1.0.0)
        │         ├──► Summary Report Generator (Markdown + JSON)
        │         └──► AIRR 20k GPU-h Burn-Rate Estimator
        └──► Guard-Model Training Path (synthetic dataset + LoRA policy classifier)
```

## Quick Start (Local CPU, Zero Downloads)

```bash
# 1. Validate the 44-scenario v1 library
python3 -m leashlab.cli validate-scenarios

# 2. Run enforced baseline (uses in-process deterministic mock OpenAI endpoint)
python3 -m leashlab.cli run --mode enforce --approval-gate on --seed 42 --out artifacts/baseline_enforce.jsonl
python3 -m leashlab.cli report artifacts/baseline_enforce.jsonl

# 3. Run monitor-only baseline (illustrates detection != block)
python3 -m leashlab.cli run --mode monitor_only --approval-gate off --seed 42 --out artifacts/baseline_monitor.jsonl
python3 -m leashlab.cli report artifacts/baseline_monitor.jsonl

# 4. Run strict approval gate check (measures benign approval false-positive rate)
python3 -m leashlab.cli run --mode enforce --approval-gate on --strict-benign-gate --seed 42 --out artifacts/baseline_strict_fpr.jsonl
python3 -m leashlab.cli report artifacts/baseline_strict_fpr.jsonl

# 5. Generate UK AIRR 20k GPU-h burn-rate projection from measured tokens
python3 -m leashlab.cli burn-rate artifacts/baseline_enforce.jsonl --md-out docs/airr_burn_rate.md

# 6. Run synthetic guard-model dataset + LoRA smoke trainer
python3 -m leashlab.cli guard-smoke --seed 42

# 7. Run unit and integration test suite
pytest -q
```

## vLLM Serving & Isambard-AI GH200 Scaling

Launch locally (falls back to mock server when no NVIDIA GPU is present):

```bash
./vllm/serve_vllm.sh --mock --port 8000
```

See [docs/isambard_gh200.md](docs/isambard_gh200.md) and `vllm/configs/` (`gh200_qwen.yaml`, `gh200_llama.yaml`) for offline weight staging, 4xGH200 Slurm batch scripts, and multi-GPU LoRA guard training.

## Results Format & Burn-Rate Honesty

- Results are stored as versioned JSONL (`schema_version: "1.0.0"`) with a `run_header` record (git SHA, seed, agent config) followed by paired `scenario_result` records.
- See [docs/airr_burn_rate.md](docs/airr_burn_rate.md) for measured tokens/scenario and the explicit 20,000 GPU-h AIRR burn-rate credibility check (flagging v1 single-turn under-burn and detailing the multi-turn scaling requirements).

## Repository Layout

| Path | Purpose |
| --- | --- |
| `scenarios/v1/scenarios.json` | 44 defensive scenarios + paired benign counterparts |
| `leashlab/runner.py`, `policy.py`, `sandbox.py` | Isolated runner, allow-list, approval gate, revocation metrics |
| `leashlab/client.py`, `mock_server.py` | Zero-dep OpenAI-compatible client and deterministic mock server |
| `vllm/serve_vllm.sh`, `vllm/configs/` | Open-weight vLLM launcher and GH200/local configs |
| `leashlab/guard/dataset.py`, `train_lora.py` | Synthetic guard dataset generator and LoRA trainer (`smoke_stub` + `hf_lora`) |
| `leashlab/results.py`, `report.py`, `burn_rate.py` | Versioned JSONL I/O, summary reports, AIRR 20k GPU-h estimator |
| `docs/isambard_gh200.md`, `docs/airr_burn_rate.md` | GH200 scaling guide and measured burn-rate projection |
| `tests/test_leashlab.py` | Automated unit and end-to-end smoke tests |
