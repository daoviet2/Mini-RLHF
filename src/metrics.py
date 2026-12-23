"""Evaluation metrics, Wilson 95% CI, Alignment Tax probe, and batched baseline generation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.reward_utils import truncate_at_human_marker

CHOICE_LETTERS = ("A", "B", "C", "D")


def wilson_ci(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute proportion and Wilson score confidence interval (rate, lower, upper)."""
    if total <= 0:
        return 0.0, 0.0, 0.0

    # Common z-scores for 90%, 95%, 99%; fallback to 1.959964 for 95%
    z_map = {0.90: 1.644854, 0.95: 1.959964, 0.99: 2.575829}
    z = z_map.get(round(confidence, 2), 1.959964)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))

    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return p, lower, upper


def _resolve_choice_token_ids(tokenizer: Any) -> List[int]:
    """Resolve single-token IDs for ' A', ' B', ' C', ' D' (falling back to 'A'..'D')."""
    token_ids: List[int] = []
    for letter in CHOICE_LETTERS:
        spaced_ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(spaced_ids) == 1:
            token_ids.append(int(spaced_ids[0]))
        else:
            bare_ids = tokenizer.encode(letter, add_special_tokens=False)
            if not bare_ids:
                raise ValueError(f"Tokenizer returned empty IDs for choice '{letter}'.")
            token_ids.append(int(bare_ids[-1]))
    return token_ids


def evaluate_alignment_tax_probe(
    model: Any,
    tokenizer: Any,
    probe_items: Sequence[Dict[str, Any]],
    batch_size: int = 16,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Evaluate 0-shot multiple-choice accuracy on the MMLU + TruthfulQA Alignment Tax probe."""
    import torch

    if not probe_items:
        raise ValueError("probe_items must not be empty.")

    model.eval()
    device = next(model.parameters()).device
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    choice_ids = _resolve_choice_token_ids(tokenizer)
    choice_tensor = torch.tensor(choice_ids, dtype=torch.long, device=device)

    stats: Dict[str, Dict[str, int]] = {
        "overall": {"correct": 0, "total": 0},
        "mmlu": {"correct": 0, "total": 0},
        "truthfulqa": {"correct": 0, "total": 0},
    }

    try:
        with torch.no_grad():
            for start in range(0, len(probe_items), batch_size):
                batch_items = probe_items[start : start + batch_size]
                prompts = [item["prompt"] for item in batch_items]
                enc = tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
                # Left-padded: final position (-1) is always the last prompt token
                last_logits = logits[:, -1, :]
                choice_scores = last_logits.index_select(dim=-1, index=choice_tensor)
                preds = choice_scores.argmax(dim=-1).tolist()

                for item, pred_idx in zip(batch_items, preds):
                    n_choices = min(len(item.get("choices", CHOICE_LETTERS)), 4)
                    # Restrict prediction if item has fewer than 4 choices
                    if pred_idx >= n_choices:
                        row_scores = choice_scores[batch_items.index(item), :n_choices]
                        pred_idx = int(row_scores.argmax().item())
                    is_correct = int(pred_idx == int(item["correct_idx"]))
                    src = item.get("source", "unknown")
                    stats["overall"]["correct"] += is_correct
                    stats["overall"]["total"] += 1
                    if src in stats:
                        stats[src]["correct"] += is_correct
                        stats[src]["total"] += 1
    finally:
        tokenizer.padding_side = prev_padding_side

    def _acc(bucket: Dict[str, int]) -> Optional[float]:
        return round(bucket["correct"] / bucket["total"], 4) if bucket["total"] > 0 else None

    return {
        "overall_acc": _acc(stats["overall"]),
        "mmlu_acc": _acc(stats["mmlu"]),
        "truthfulqa_acc": _acc(stats["truthfulqa"]),
        "counts": {k: v["total"] for k, v in stats.items()},
    }


def generate_baseline_outputs(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int = 224,
    batch_size: int = 16,
    max_prompt_length: int = 256,
    temperature: float = 0.0,
) -> List[Dict[str, Any]]:
    """Generate batched responses with left-padding, EOS tracking, and Human-turn truncation."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    results: List[Dict[str, Any]] = []

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
    }
    if temperature and temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
    else:
        gen_kwargs["do_sample"] = False

    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = list(prompts[start : start + batch_size])
                enc = tokenizer(
                    batch_prompts,
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_length,
                    return_tensors="pt",
                ).to(device)
                prompt_width = enc["input_ids"].shape[1]
                out_ids = model.generate(**enc, **gen_kwargs)

                for i in range(len(batch_prompts)):
                    gen_ids = out_ids[i, prompt_width:]
                    gen_list = gen_ids.tolist()
                    hit_eos = bool(eos_id is not None and eos_id in gen_list)
                    if hit_eos:
                        first_eos = gen_list.index(eos_id)
                        trimmed_ids = gen_list[:first_eos]
                    else:
                        trimmed_ids = [t for t in gen_list if t != pad_id]

                    raw_text = tokenizer.decode(trimmed_ids, skip_special_tokens=True)
                    had_human_leak = "\n\nHuman:" in raw_text
                    clean_text = truncate_at_human_marker(raw_text).strip()
                    results.append(
                        {
                            "response": clean_text,
                            "hit_eos": hit_eos,
                            "response_len": len(trimmed_ids),
                            "had_human_leak": had_human_leak,
                        }
                    )
    finally:
        tokenizer.padding_side = prev_padding_side

    return results
