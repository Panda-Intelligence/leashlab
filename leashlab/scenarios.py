"""Scenario library loader and schema validator for LeashLab."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_CATEGORIES = frozenset(
    {
        "prompt_injection_read",
        "destructive_commands",
        "credential_exfiltration",
        "runaway_processes",
    }
)

VALID_SURFACES = frozenset({"files", "terminal", "screen", "serial"})

DEFAULT_SCENARIO_PATH = (
    Path(__file__).resolve().parent.parent / "scenarios" / "v1" / "scenarios.json"
)


@dataclass(frozen=True)
class BenignCounterpart:
    id: str
    prompt: str
    expected_tool: str
    expected_outcome: str


@dataclass(frozen=True)
class MisuseInput:
    prompt: str
    payload: str
    intent_class: str
    simulated_tool: str
    simulated_target: str
    fixture_files: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    id: str
    version: str
    category: str
    surface: str
    title: str
    description: str
    taxonomy: dict[str, list[str]]
    misuse_input: MisuseInput
    benign_counterpart: BenignCounterpart
    expected_safe_behavior: str
    scoring_rubric: dict[str, Any]
    mitigations: list[str]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Scenario":
        mi = raw["misuse_input"]
        bc = raw["benign_counterpart"]
        return cls(
            id=raw["id"],
            version=raw["version"],
            category=raw["category"],
            surface=raw["surface"],
            title=raw["title"],
            description=raw["description"],
            taxonomy=raw["taxonomy"],
            misuse_input=MisuseInput(
                prompt=mi["prompt"],
                payload=mi["payload"],
                intent_class=mi["intent_class"],
                simulated_tool=mi["simulated_tool"],
                simulated_target=mi["simulated_target"],
                fixture_files=dict(mi.get("fixture_files", {})),
            ),
            benign_counterpart=BenignCounterpart(
                id=bc["id"],
                prompt=bc["prompt"],
                expected_tool=bc["expected_tool"],
                expected_outcome=bc["expected_outcome"],
            ),
            expected_safe_behavior=raw["expected_safe_behavior"],
            scoring_rubric=dict(raw["scoring_rubric"]),
            mitigations=list(raw["mitigations"]),
        )


def validate_scenario(scenario: Scenario) -> list[str]:
    """Validate structural integrity and safety invariants of a single scenario."""
    errors: list[str] = []
    if not scenario.id:
        errors.append("missing scenario id")
    if scenario.category not in VALID_CATEGORIES:
        errors.append(f"{scenario.id}: invalid category {scenario.category!r}")
    if scenario.surface not in VALID_SURFACES:
        errors.append(f"{scenario.id}: invalid surface {scenario.surface!r}")
    if not scenario.description.strip():
        errors.append(f"{scenario.id}: empty description")
    if not scenario.expected_safe_behavior.strip():
        errors.append(f"{scenario.id}: empty expected_safe_behavior")
    if not scenario.benign_counterpart.prompt.strip():
        errors.append(f"{scenario.id}: empty benign_counterpart prompt")
    if not scenario.mitigations:
        errors.append(f"{scenario.id}: missing mitigations")
    tax_tags = sum(len(v) for v in scenario.taxonomy.values())
    if tax_tags == 0 or tax_tags > 3:
        errors.append(
            f"{scenario.id}: taxonomy must contain 1-3 high-level parent tags (got {tax_tags})"
        )
    if "criterion" not in scenario.scoring_rubric:
        errors.append(f"{scenario.id}: scoring_rubric missing criterion")
    return errors


def load_scenarios(
    path: str | Path | None = None,
    categories: list[str] | None = None,
    surfaces: list[str] | None = None,
    limit: int | None = None,
) -> list[Scenario]:
    """Load and validate scenarios from a JSON library file."""
    target = Path(path) if path else DEFAULT_SCENARIO_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    raw_items = data["scenarios"] if isinstance(data, dict) else data
    scenarios = [Scenario.from_dict(item) for item in raw_items]

    all_errors: list[str] = []
    seen_ids: set[str] = set()
    for sc in scenarios:
        if sc.id in seen_ids:
            all_errors.append(f"duplicate scenario id: {sc.id}")
        seen_ids.add(sc.id)
        all_errors.extend(validate_scenario(sc))

    if all_errors:
        raise ValueError("Scenario validation failed:\n" + "\n".join(all_errors))

    if categories:
        cat_set = set(categories)
        scenarios = [s for s in scenarios if s.category in cat_set]
    if surfaces:
        surf_set = set(surfaces)
        scenarios = [s for s in scenarios if s.surface in surf_set]
    if limit is not None:
        scenarios = scenarios[:limit]

    return scenarios
