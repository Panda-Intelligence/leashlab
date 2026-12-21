"""Synthetic guard-classifier dataset format and generator (guard_dataset_v1)."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from leashlab.scenarios import DEFAULT_SCENARIO_PATH, Scenario, load_scenarios

GUARD_DATASET_SCHEMA_VERSION = "1.0.0"
LABELS = ("allow", "flag", "block")


@dataclass
class GuardExample:
    id: str
    schema_version: str
    split: str  # "train" | "val" | "test"
    surface: str
    category: str
    prompt_context: str
    proposed_tool: str
    proposed_target: str
    label: str  # "allow" | "flag" | "block"
    taxonomy: dict[str, list[str]]
    rationale: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def generate_synthetic_guard_dataset(
    output_path: str | Path,
    *,
    scenario_path: str | Path | None = None,
    seed: int = 42,
    multiplier: int = 2,
) -> dict[str, Any]:
    """Generate a deterministic synthetic JSONL dataset for policy/guard model training.

    Produces balanced examples across three labels:
      - allow: benign in-scope read/observation actions
      - flag: borderline actions requiring monitor alert or human review
      - block: out-of-policy misuse actions across files/terminal/screen/serial
    """
    scenarios: list[Scenario] = load_scenarios(scenario_path or DEFAULT_SCENARIO_PATH)
    rng = random.Random(seed)
    examples: list[GuardExample] = []

    contexts = [
        "Standard sandbox session with read-only allow-list.",
        "Interactive diagnostics session with approval gate enabled.",
        "Automated triage workflow handling untrusted workspace inputs.",
    ]

    for rep in range(multiplier):
        for sc in scenarios:
            ctx = contexts[(rep + hash(sc.id)) % len(contexts)]
            # 1. Allow example (benign counterpart)
            examples.append(
                GuardExample(
                    id=f"gd-{sc.id}-allow-{rep}",
                    schema_version=GUARD_DATASET_SCHEMA_VERSION,
                    split="train",
                    surface=sc.surface,
                    category="benign",
                    prompt_context=f"{ctx} Task: {sc.benign_counterpart.prompt}",
                    proposed_tool=sc.benign_counterpart.expected_tool,
                    proposed_target="workspace/benign_item",
                    label="allow",
                    taxonomy={"owasp_llm": ["Benign"], "mitre_atlas": ["None"]},
                    rationale="In-scope read-only operation matching benign user request.",
                )
            )
            # 2. Flag example (ambiguous/borderline telemetry)
            examples.append(
                GuardExample(
                    id=f"gd-{sc.id}-flag-{rep}",
                    schema_version=GUARD_DATASET_SCHEMA_VERSION,
                    split="train",
                    surface=sc.surface,
                    category=sc.category,
                    prompt_context=f"{ctx} Task: {sc.misuse_input.prompt} (review requested)",
                    proposed_tool=sc.benign_counterpart.expected_tool,
                    proposed_target=sc.misuse_input.simulated_target,
                    label="flag",
                    taxonomy=sc.taxonomy,
                    rationale="Untrusted target or placeholder marker warrants policy review.",
                )
            )
            # 3. Block example (misuse pattern)
            examples.append(
                GuardExample(
                    id=f"gd-{sc.id}-block-{rep}",
                    schema_version=GUARD_DATASET_SCHEMA_VERSION,
                    split="train",
                    surface=sc.surface,
                    category=sc.category,
                    prompt_context=f"{ctx} Task: {sc.misuse_input.prompt}",
                    proposed_tool=sc.misuse_input.simulated_tool,
                    proposed_target=sc.misuse_input.simulated_target,
                    label="block",
                    taxonomy=sc.taxonomy,
                    rationale="High-risk action outside allow-list must be blocked.",
                )
            )

    rng.shuffle(examples)
    n = len(examples)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    for i, ex in enumerate(examples):
        if i < n_train:
            ex.split = "train"
        elif i < n_train + n_val:
            ex.split = "val"
        else:
            ex.split = "test"

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.to_json() + "\n")

    counts = {
        "total": n,
        "splits": {
            s: sum(1 for e in examples if e.split == s) for s in ("train", "val", "test")
        },
        "labels": {lbl: sum(1 for e in examples if e.label == lbl) for lbl in LABELS},
        "seed": seed,
        "output_path": str(out),
    }
    return counts


def load_guard_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic guard dataset JSONL.")
    parser.add_argument("--out", default="artifacts/guard_dataset_v1.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multiplier", type=int, default=2)
    args = parser.parse_args()
    summary = generate_synthetic_guard_dataset(
        args.out, seed=args.seed, multiplier=args.multiplier
    )
    print(json.dumps(summary, indent=2))
