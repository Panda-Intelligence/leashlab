# UK AIRR Isambard-AI (GH200) 20,000 GPU-h Burn-Rate Projection

- **Measured v1 Mean Tokens/Scenario**: `510.68` (from `run-20261221T020825Z-a849c4`)
- **v1 As-Is Credibility Status**: **UNDERBURN_FLAG** (30.68 / 20,000 GPU-h, 0.15%)
- **Scaled AIRR v2 Plan Status**: **CREDIBLE_BURN** (19,526.8 / 20,000 GPU-h, 97.6%)

## Allocation Comparison (GPU-Hours on NVIDIA GH200)

| Bucket | AIRR Target (GPU-h) | v1 As-Is (GPU-h) | Scaled AIRR v2 (GPU-h) |
| --- | ---: | ---: | ---: |
| `sweeps` | 8,000 | 0.94 | 8,045.2 |
| `adaptive` | 4,000 | 2.81 | 3,620.3 |
| `guard_training` | 5,000 | 25.00 | 4,850.0 |
| `replication` | 2,000 | 0.47 | 2,011.3 |
| `contingency` | 1,000 | 1.46 | 1,000.0 |
| **Total** | **20,000** | **30.68** | **19,526.8** |

## Flag & Honest Assessment

- **v1 Warning (`UNDERBURN_FLAG`)**: DOES NOT CREDIBLY BURN 20,000 GPU-h: v1 single-turn harness (~511 tok/scenario x 44 scenarios) projects only ~30.7 GPU-h (0.15% of allocation). To justify 20k GH200 GPU-h, workload must scale to multi-turn long-context agent trajectories, 70B-class models, adaptive co-simulation, and large-scale guard training/distillation.
- **Scaled Requirement (`CREDIBLE_BURN`)**: Projected 19,526.8 / 20,000 GPU-h (97.6%). Credible burn requires expanding from 44 single-turn v1 scenarios to ~400 multi-turn agent trajectories (~24k tok/scenario), evaluating 20 open-weight 32B-70B+ checkpoints across 12 policy/gate configs x 8 seeds, running attacker-defender adaptive loops, and training multi-scale (7B-32B) guard models on trajectory-level datasets.

## Scaling Levers Required Before AIRR Compute Drawdown

1. **Multi-turn interactive trajectories**: Expand single-turn probes (~500 tok) to 16–32 turn sandbox sessions with realistic log/OCR/serial buffers (~24k tok/scenario).
2. **Model frontier breadth**: Sweep 20+ open-weight checkpoints (7B, 32B, 70B/72B, MoE) across 12 control-plane configurations (allow-list, approval gate, guard model thresholds, monitor-only vs enforce).
3. **Adaptive red-team/defense co-simulation**: Run iterative adaptive evaluation loops rather than static one-shot prompts.
4. **Full guard-model curriculum**: Scale from tiny LoRA stubs to 7B–32B policy/guard models trained with SFT + DPO on trajectory-level synthetic and sandbox rollouts.
