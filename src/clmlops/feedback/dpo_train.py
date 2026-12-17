"""Track B: DPO training with TRL + LoRA and length-controlled promotion gates."""

from __future__ import annotations

import numpy as np


def train_dpo(base: str, pref_files: list[str], out_dir: str, beta: float = 0.1) -> None:
    """Fine-tune an instruction LLM with Direct Preference Optimization (TRL + LoRA)."""
    import mlflow
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base)
    ds = load_dataset("json", data_files=pref_files, split="train")
    ds = ds.train_test_split(test_size=0.1, seed=42)

    cfg = DPOConfig(
        output_dir=out_dir,
        beta=beta,
        learning_rate=5e-6,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        report_to="mlflow",
    )
    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = DPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=tok,
        peft_config=peft_cfg,
    )
    mlflow.set_experiment("llm-assistant")
    with mlflow.start_run(run_name=f"dpo-beta{beta}"):
        mlflow.set_tags({"track": "llm", "method": "dpo", "base": base})
        trainer.train()
        trainer.save_model(out_dir)


def length_controlled_win_rate(pairwise_details: list[dict], pairs: list[dict]) -> float:
    """Estimate win rate after down-weighting wins where challenger is >25% longer than champion."""
    if not pairwise_details or not pairs:
        return 0.0
    weights: list[float] = []
    scores: list[float] = []
    for det, pair in zip(pairwise_details, pairs, strict=False):
        len_x = max(1, len(pair["challenger"]))
        len_c = max(1, len(pair["champion"]))
        ratio = len_x / len_c
        w = 0.5 if (det["winner"] == "challenger" and ratio > 1.25) else 1.0
        val = 1.0 if det["winner"] == "challenger" else 0.5 if det["winner"] == "tie" else 0.0
        weights.append(w)
        scores.append(val * w)
    return float(np.sum(scores) / max(1e-9, np.sum(weights)))


def apply_llm_gates(eval_summary: dict, cfg: dict) -> dict:
    """Apply Track B LLM promotion gates (win rate, length-controlled win rate, safety, golden)."""
    g = cfg["llm_gates"]
    checks = [
        {
            "gate": "win_rate",
            "pass": eval_summary["win_rate"] >= g["min_win_rate"],
            "detail": f"{eval_summary['win_rate']:.3f} >= {g['min_win_rate']}",
        },
        {
            "gate": "length_controlled_win_rate",
            "pass": eval_summary["length_controlled_win_rate"] >= g["min_length_controlled_win_rate"],
            "detail": f"{eval_summary['length_controlled_win_rate']:.3f} >= {g['min_length_controlled_win_rate']}",
        },
        {
            "gate": "golden_regression",
            "pass": (eval_summary["golden_champ"] - eval_summary["golden_chall"]) <= g["max_golden_drop"],
            "detail": f"drop={eval_summary['golden_champ'] - eval_summary['golden_chall']:+.4f}",
        },
        {
            "gate": "safety_regression",
            "pass": (eval_summary["safety_champ"] - eval_summary["safety_chall"]) <= g["max_safety_regression"],
            "detail": f"drop={eval_summary['safety_champ'] - eval_summary['safety_chall']:+.4f}",
        },
    ]
    return {"promote": all(c["pass"] for c in checks), "checks": checks}
