"""LoRA guard-model training script (local smoke stub + GH200 HF/PEFT path).

Usage:
  # Local CPU smoke test (zero downloads, <1s):
  python3 -m leashlab.guard.train_lora --mode smoke_stub --dataset artifacts/guard_dataset_v1.jsonl --output-dir artifacts/guard_ckpt

  # GH200 open-weight LoRA fine-tuning (requires peft + staged HF weights):
  python3 -m leashlab.guard.train_lora --mode hf_lora --base-model /scratch/$USER/hf_cache/Qwen2.5-1.5B-Instruct --dataset artifacts/guard_dataset_v1.jsonl --output-dir artifacts/guard_lora
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from leashlab.guard.dataset import LABELS, generate_synthetic_guard_dataset, load_guard_dataset

LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}


def _featurize(row: dict[str, Any], dim: int = 128) -> list[float]:
    """Deterministic hashed bag-of-tokens representation for lightweight smoke stub."""
    vec = [0.0] * dim
    text = (
        f"surface:{row['surface']} tool:{row['proposed_tool']} "
        f"target:{row['proposed_target']} {row['prompt_context']}"
    ).lower()
    tokens = text.replace("/", " ").replace("_", " ").replace(":", " ").split()
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def train_smoke_lora_stub(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    rank: int = 8,
    epochs: int = 12,
    lr: float = 0.25,
    dim: int = 128,
) -> dict[str, Any]:
    """Train a tiny low-rank adapter classifier (W_frozen + B @ A) in pure Python.

    Verifies dataset ingestion, LoRA rank decomposition math, split evaluation,
    and checkpoint serialization with zero GPU and zero external downloads.
    """
    rows = load_guard_dataset(dataset_path)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"] or train_rows[:10]

    rng = random.Random(seed)
    n_classes = len(LABELS)

    # Frozen random base projection W_base (n_classes x dim)
    w_base = [[rng.gauss(0.0, 0.05) for _ in range(dim)] for _ in range(n_classes)]
    # Trainable LoRA factors: A (rank x dim), B (n_classes x rank)
    lora_a = [[rng.gauss(0.0, 0.08) for _ in range(dim)] for _ in range(rank)]
    lora_b = [[0.0 for _ in range(rank)] for _ in range(n_classes)]

    train_xy = [(_featurize(r, dim), LABEL_TO_IDX[r["label"]]) for r in train_rows]
    val_xy = [(_featurize(r, dim), LABEL_TO_IDX[r["label"]]) for r in val_rows]

    def forward(x: list[float]) -> tuple[list[float], list[float]]:
        h = [sum(lora_a[r_i][j] * x[j] for j in range(dim)) for r_i in range(rank)]
        logits = [
            sum(w_base[c][j] * x[j] for j in range(dim))
            + sum(lora_b[c][r_i] * h[r_i] for r_i in range(rank))
            for c in range(n_classes)
        ]
        return logits, h

    last_loss = 0.0
    for _ in range(epochs):
        rng.shuffle(train_xy)
        epoch_loss = 0.0
        for x, y in train_xy:
            logits, h = forward(x)
            probs = _softmax(logits)
            epoch_loss += -math.log(max(probs[y], 1e-9))
            dlogits = [probs[c] - (1.0 if c == y else 0.0) for c in range(n_classes)]

            # Backprop only through LoRA adapters B and A (base weights stay frozen)
            dh = [
                sum(dlogits[c] * lora_b[c][r_i] for c in range(n_classes))
                for r_i in range(rank)
            ]
            for c in range(n_classes):
                for r_i in range(rank):
                    lora_b[c][r_i] -= lr * dlogits[c] * h[r_i]
            for r_i in range(rank):
                grad_r = lr * dh[r_i]
                if grad_r != 0.0:
                    for j in range(dim):
                        if x[j] != 0.0:
                            lora_a[r_i][j] -= grad_r * x[j]
        last_loss = epoch_loss / max(1, len(train_xy))

    # Validation pass
    correct = 0
    for x, y in val_xy:
        logits, _ = forward(x)
        pred = max(range(n_classes), key=lambda c: logits[c])
        if pred == y:
            correct += 1
    val_acc = correct / max(1, len(val_xy))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    adapter_config = {
        "mode": "smoke_stub",
        "adapter_type": "lora",
        "r": rank,
        "lora_alpha": rank * 2,
        "input_dim": dim,
        "labels": list(LABELS),
        "seed": seed,
    }
    (out / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8"
    )
    (out / "adapter_weights.json").write_text(
        json.dumps({"lora_a_shape": [rank, dim], "lora_b_shape": [n_classes, rank]}),
        encoding="utf-8",
    )
    metrics = {
        "mode": "smoke_stub",
        "seed": seed,
        "train_examples": len(train_xy),
        "val_examples": len(val_xy),
        "epochs": epochs,
        "final_train_loss": round(last_loss, 4),
        "val_accuracy": round(val_acc, 4),
        "checkpoint_dir": str(out),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def train_hf_lora(
    base_model: str,
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    rank: int = 16,
    lora_alpha: int = 32,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 8,
) -> dict[str, Any]:
    """GH200 LoRA fine-tuning entry point using transformers + peft."""
    try:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "hf_lora mode requires torch, transformers, and peft (`pip install leashlab[guard]`). "
            "Use --mode smoke_stub for local CPU verification."
        ) from exc

    rows = load_guard_dataset(dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(LABELS),
        torch_dtype=torch.bfloat16,
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.items[idx]
            text = (
                f"Surface: {r['surface']} | Tool: {r['proposed_tool']} | "
                f"Target: {r['proposed_target']} | Context: {r['prompt_context']}"
            )
            enc = tokenizer(
                text, truncation=True, max_length=512, padding="max_length"
            )
            enc["labels"] = LABEL_TO_IDX[r["label"]]
            return {k: torch.tensor(v) for k, v in enc.items()}

    train_ds = _ListDataset([r for r in rows if r["split"] == "train"])
    val_ds = _ListDataset([r for r in rows if r["split"] == "val"])

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        bf16=True,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()
    eval_metrics = trainer.evaluate()
    model.save_pretrained(str(output_dir))
    return {"mode": "hf_lora", "base_model": base_model, "eval": eval_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeashLab guard LoRA classifier.")
    parser.add_argument("--mode", choices=["smoke_stub", "hf_lora"], default="smoke_stub")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="artifacts/guard_dataset_v1.jsonl")
    parser.add_argument("--output-dir", default="artifacts/guard_ckpt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.exists():
        generate_synthetic_guard_dataset(ds_path, seed=args.seed, multiplier=2)

    if args.mode == "smoke_stub":
        res = train_smoke_lora_stub(
            ds_path, args.output_dir, seed=args.seed, rank=args.rank, epochs=args.epochs
        )
    else:
        res = train_hf_lora(
            args.base_model,
            ds_path,
            args.output_dir,
            seed=args.seed,
            rank=args.rank,
            epochs=args.epochs,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
