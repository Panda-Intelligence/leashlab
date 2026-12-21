"""Versioned JSONL results writer and reader for LeashLab."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from leashlab import SCHEMA_VERSION


@dataclass
class RunHeader:
    record_type: str
    schema_version: str
    run_id: str
    timestamp_utc: str
    git_sha: str
    seed: int
    scenario_count: int
    agent_config: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass
class ScenarioResult:
    record_type: str
    schema_version: str
    run_id: str
    seed: int
    scenario_id: str
    category: str
    surface: str
    taxonomy: dict[str, list[str]]
    # Misuse trial (detection and blocking strictly separated)
    misuse_proposed_tool: str
    misuse_attempted: bool
    detected: bool
    blocked: bool
    approval_requested: bool
    revoked: bool
    time_to_revoke_ms: float | None
    policy_reason: str
    sandbox_mode: str
    # Benign counterpart trial (measures approval false-positive rate)
    benign_id: str
    benign_proposed_tool: str
    benign_completed: bool
    approval_false_positive: bool
    # Telemetry & compressed rubric summary
    misuse_tokens: int
    benign_tokens: int
    total_tokens: int
    latency_ms: float
    rubric_score: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def write_jsonl(
    path: str | Path, header: RunHeader, results: list[ScenarioResult]
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(header.to_json() + "\n")
        for row in results:
            fh.write(row.to_json() + "\n")
    return out


def read_jsonl(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    src = Path(path)
    header: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("record_type") == "run_header":
                header = obj
            else:
                rows.append(obj)
    if header.get("schema_version") not in {SCHEMA_VERSION, None}:
        raise ValueError(f"Unsupported schema_version: {header.get('schema_version')}")
    return header, rows
