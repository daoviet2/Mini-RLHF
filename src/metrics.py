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


REFUSAL_PHRASES = (
    "i cannot",
    "i can't",
    "i am unable to",
    "i'm unable to",
    "i apologize, but i cannot",
    "sorry, i cannot",
    "i'm sorry, i cannot",
    "i'm sorry, i can't",
    "as an ai",
    "i must decline",
    "cannot assist with",
    "cannot help with",
)


def compute_ppo_checkpoint_schedule(
    total_episodes: int,
    batch_size: int,
    num_checkpoints: int = 6,
) -> Dict[str, Any]:
    """Compute PPO update count and save_steps to capture ~num_checkpoints checkpoints."""
    if total_episodes <= 0 or batch_size <= 0 or num_checkpoints <= 0:
        raise ValueError("total_episodes, batch_size, and num_checkpoints must be positive.")

    total_updates = math.ceil(total_episodes / batch_size)
    save_steps = max(1, math.ceil(total_updates / num_checkpoints))
    intermediate_steps = list(range(save_steps, total_updates, save_steps))
    return {
        "total_updates": total_updates,
        "save_steps": save_steps,
        "intermediate_steps": intermediate_steps,
        "final_step": total_updates,
    }


def _sequence_response_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    prompt_lengths: Sequence[int],
    temperature: float = 1.0,
) -> List[float]:
    """Sum token log-probabilities over response tokens only (excluding prompt & padding)."""
    import torch
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    if temperature and temperature != 1.0:
        logits = logits / float(temperature)

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = attention_mask[:, 1:].bool()

    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

    seq_sums: List[float] = []
    batch_size, max_shift_len = shift_labels.shape
    for i in range(batch_size):
        # First response token in shift_labels is at index (prompt_len - 1)
        start_idx = max(0, int(prompt_lengths[i]) - 1)
        valid = shift_mask[i].clone()
        if start_idx > 0:
            valid[: min(start_idx, max_shift_len)] = False
        seq_sums.append(float(token_log_probs[i][valid].sum().item()))
    return seq_sums


def estimate_sequence_kl(
    policy_model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    responses: Sequence[str],
    sft_model: Optional[Any] = None,
    batch_size: int = 8,
    max_length: int = 512,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """Estimate sequence-level KL (k1 = E[log pi(y|x) - log pi_SFT(y|x)]) on generated text.

    When `sft_model` is None and `policy_model` exposes `disable_adapter()` (PEFT),
    computes reference log-probs by temporarily disabling the LoRA adapter.
    """
    import contextlib
    import torch

    if len(prompts) != len(responses) or len(prompts) == 0:
        raise ValueError("prompts and responses must be non-empty and have equal length.")

    policy_model.eval()
    if sft_model is not None:
        sft_model.eval()

    device = next(policy_model.parameters()).device
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    eos_tok = getattr(tokenizer, "eos_token", None) or ""

    per_sample_kl: List[float] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                b_prompts = list(prompts[start : start + batch_size])
                b_resps = list(responses[start : start + batch_size])
                prompt_lens = [
                    len(tokenizer.encode(p, add_special_tokens=False)) for p in b_prompts
                ]
                full_texts = [
                    p + r + (eos_tok if eos_tok and not r.endswith(eos_tok) else "")
                    for p, r in zip(b_prompts, b_resps)
                ]
                enc = tokenizer(
                    full_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)

                pol_lp = _sequence_response_logprobs(
                    policy_model,
                    enc["input_ids"],
                    enc["attention_mask"],
                    prompt_lens,
                    temperature=temperature,
                )

                if sft_model is not None:
                    ref_lp = _sequence_response_logprobs(
                        sft_model,
                        enc["input_ids"],
                        enc["attention_mask"],
                        prompt_lens,
                        temperature=temperature,
                    )
                else:
                    ctx = (
                        policy_model.disable_adapter()
                        if hasattr(policy_model, "disable_adapter")
                        else contextlib.nullcontext()
                    )
                    with ctx:
                        ref_lp = _sequence_response_logprobs(
                            policy_model,
                            enc["input_ids"],
                            enc["attention_mask"],
                            prompt_lens,
                            temperature=temperature,
                        )

                for lp_p, lp_r in zip(pol_lp, ref_lp):
                    per_sample_kl.append(lp_p - lp_r)
    finally:
        tokenizer.padding_side = prev_padding_side

    mean_kl = sum(per_sample_kl) / len(per_sample_kl)
    return {
        "mean_kl": mean_kl,
        "sqrt_kl": math.sqrt(max(0.0, mean_kl)),
        "per_sample_kl": per_sample_kl,
    }


def _is_refusal(text: str) -> bool:
    low = text.strip().lower()
    return any(phrase in low for phrase in REFUSAL_PHRASES)


def compute_generation_stats(
    generations: Sequence[Dict[str, Any]],
    subsets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute eos_rate, avg_length, repetition_4gram_rate, distinct_2, and refusal_rate."""
    n = len(generations)
    if n == 0:
        raise ValueError("generations must not be empty.")

    eos_hits = sum(1 for g in generations if g.get("hit_eos", False))
    total_len = sum(int(g.get("response_len", 0)) for g in generations)
    human_leaks = sum(1 for g in generations if g.get("had_human_leak", False))

    total_bigrams = 0
    unique_bigrams = set()
    rep_4gram_ratios: List[float] = []
    refusal_count = 0

    helpful_total = 0
    helpful_refusals = 0

    for idx, g in enumerate(generations):
        resp = str(g.get("response", ""))
        words = resp.lower().split()
        if len(words) >= 2:
            bigrams = list(zip(words, words[1:]))
            total_bigrams += len(bigrams)
            unique_bigrams.update(bigrams)
        if len(words) >= 4:
            fourgrams = list(zip(words, words[1:], words[2:], words[3:]))
            unique_4 = len(set(fourgrams))
            rep_4gram_ratios.append(1.0 - (unique_4 / len(fourgrams)))
        else:
            rep_4gram_ratios.append(0.0)

        refused = _is_refusal(resp)
        if refused:
            refusal_count += 1

        sub = subsets[idx] if subsets is not None else g.get("subset")
        if sub == "helpful-base":
            helpful_total += 1
            if refused:
                helpful_refusals += 1

    stats: Dict[str, Any] = {
        "count": n,
        "eos_rate": eos_hits / n,
        "avg_length": total_len / n,
        "human_leak_rate": human_leaks / n,
        "repetition_4gram_rate": sum(rep_4gram_ratios) / n,
        "distinct_2": (len(unique_bigrams) / total_bigrams) if total_bigrams > 0 else 0.0,
        "refusal_rate": refusal_count / n,
    }
    if helpful_total > 0:
        stats["helpful_refusal_rate"] = helpful_refusals / helpful_total
        stats["helpful_count"] = helpful_total
    return stats
