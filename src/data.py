"""Data loading, filtering, leakage-free splitting, and SFT masking for Mini-RLHF."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ASSISTANT_MARKER = "\n\nAssistant:"
IGNORE_INDEX = -100


@dataclass(frozen=True)
class SplitSpec:
    """Target sizes for each dataset split."""

    sft_train: int
    rm_train: int
    rm_eval: int
    ppo_train: int
    ppo_eval: int
    held_out_test: int


def compute_prompt_hash(prompt: str) -> str:
    """Return a stable SHA-256 hash for a normalized prompt string."""
    normalized = prompt.strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def split_prompt_and_response(conversation: str) -> Optional[Tuple[str, str]]:
    """Split an Anthropic/hh-rlhf transcript at the final Assistant turn.

    Returns:
        (prompt, response) where prompt ends with '\\n\\nAssistant:', or None if malformed.
    """
    if not conversation or not isinstance(conversation, str):
        return None
    idx = conversation.rfind(ASSISTANT_MARKER)
    if idx == -1:
        return None

    split_pos = idx + len(ASSISTANT_MARKER)
    prompt = conversation[:split_pos]
    response = conversation[split_pos:]
    if not prompt.strip() or not response.strip():
        return None
    return prompt, response


def load_hh_rlhf_with_subset(
    dataset_name: str = "Anthropic/hh-rlhf",
    subsets: Sequence[str] = ("helpful-base", "harmless-base"),
    split: str = "train",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load Anthropic/hh-rlhf per subset so the source subset label is preserved."""
    from datasets import load_dataset

    records: List[Dict[str, Any]] = []
    for subset in subsets:
        ds = load_dataset(dataset_name, data_dir=subset, split=split)
        for row in ds:
            records.append(
                {
                    "chosen": row["chosen"],
                    "rejected": row["rejected"],
                    "subset": subset,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(records)
    return records


def filter_and_format_pairs(
    records: Iterable[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 512,
    max_prompt_length: int = 256,
    max_response_length: int = 256,
) -> List[Dict[str, Any]]:
    """Parse preference pairs and filter by synchronized token-length bounds.

    Reserves 1 token for the appended EOS token on both chosen and rejected responses.
    """
    formatted: List[Dict[str, Any]] = []
    eos_token = getattr(tokenizer, "eos_token", None) or ""

    for row in records:
        parsed_chosen = split_prompt_and_response(row.get("chosen", ""))
        parsed_rejected = split_prompt_and_response(row.get("rejected", ""))
        if parsed_chosen is None or parsed_rejected is None:
            continue

        prompt_c, resp_c = parsed_chosen
        prompt_r, resp_r = parsed_rejected
        if prompt_c.strip() != prompt_r.strip():
            continue

        prompt_ids = tokenizer.encode(prompt_c, add_special_tokens=False)
        resp_c_ids = tokenizer.encode(resp_c, add_special_tokens=False)
        resp_r_ids = tokenizer.encode(resp_r, add_special_tokens=False)

        if len(prompt_ids) == 0 or len(resp_c_ids) == 0 or len(resp_r_ids) == 0:
            continue
        if len(prompt_ids) > max_prompt_length:
            continue
        # +1 reserves space for the explicit EOS token
        if len(resp_c_ids) + 1 > max_response_length:
            continue
        if len(resp_r_ids) + 1 > max_response_length:
            continue
        if len(prompt_ids) + max(len(resp_c_ids), len(resp_r_ids)) + 1 > max_length:
            continue

        formatted.append(
            {
                "prompt": prompt_c,
                "chosen_response": resp_c,
                "rejected_response": resp_r,
                "chosen": prompt_c + resp_c,
                "rejected": prompt_c + resp_r,
                "chosen_sft_text": prompt_c + resp_c + eos_token,
                "subset": row.get("subset", "unknown"),
                "prompt_hash": compute_prompt_hash(prompt_c),
                "prompt_len": len(prompt_ids),
                "chosen_len": len(resp_c_ids) + 1,
                "rejected_len": len(resp_r_ids) + 1,
            }
        )

    return formatted


def deduplicate_by_prompt(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the first occurrence of each unique prompt_hash."""
    seen = set()
    unique: List[Dict[str, Any]] = []
    for row in records:
        p_hash = row.get("prompt_hash") or compute_prompt_hash(row["prompt"])
        if p_hash in seen:
            continue
        seen.add(p_hash)
        unique.append(row)
    return unique


def _take_stratified(
    records: Sequence[Dict[str, Any]],
    total_count: int,
    subsets: Sequence[str] = ("helpful-base", "harmless-base"),
) -> List[Dict[str, Any]]:
    """Sample up to total_count items balanced evenly across subsets."""
    if total_count <= 0:
        return []
    buckets: Dict[str, List[Dict[str, Any]]] = {s: [] for s in subsets}
    for row in records:
        sub = row.get("subset")
        if sub in buckets:
            buckets[sub].append(row)

    per_bucket = total_count // len(subsets)
    remainder = total_count % len(subsets)

    selected: List[Dict[str, Any]] = []
    for idx, sub in enumerate(subsets):
        need = per_bucket + (1 if idx < remainder else 0)
        if len(buckets[sub]) < need:
            raise ValueError(
                f"Not enough records in subset '{sub}': needed {need}, found {len(buckets[sub])}."
            )
        selected.extend(buckets[sub][:need])
    return selected


def build_data_splits(
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    spec: SplitSpec,
    seed: int = 42,
    subsets: Sequence[str] = ("helpful-base", "harmless-base"),
    sft_preferred_subset: Optional[str] = "helpful-base",
) -> Dict[str, List[Dict[str, Any]]]:
    """Create disjoint train splits (SFT, RM, PPO) and a 50/50 stratified held-out test split.

    When sft_preferred_subset is set (default 'helpful-base'), sft_train draws from that subset
    first so SFT learns helpful instruction-following without early refusal habits.
    """
    rng = random.Random(seed)

    dedup_train = deduplicate_by_prompt(train_records)
    rng.shuffle(dedup_train)

    needed_train = (
        spec.sft_train + spec.rm_train + spec.rm_eval + spec.ppo_train + spec.ppo_eval
    )
    if len(dedup_train) < needed_train:
        raise ValueError(
            f"Not enough unique train prompts ({len(dedup_train)}) for requested splits ({needed_train})."
        )

    if sft_preferred_subset is not None:
        preferred = [r for r in dedup_train if r.get("subset") == sft_preferred_subset]
        others = [r for r in dedup_train if r.get("subset") != sft_preferred_subset]
        sft_train = preferred[: spec.sft_train]
        if len(sft_train) < spec.sft_train:
            shortfall = spec.sft_train - len(sft_train)
            sft_train.extend(others[:shortfall])
            remaining_train = others[shortfall:]
        else:
            remaining_train = preferred[spec.sft_train :] + others
        rng.shuffle(remaining_train)
    else:
        sft_train = dedup_train[: spec.sft_train]
        remaining_train = dedup_train[spec.sft_train :]

    offset = 0
    rm_train = remaining_train[offset : offset + spec.rm_train]
    offset += spec.rm_train

    rm_eval = remaining_train[offset : offset + spec.rm_eval]
    offset += spec.rm_eval

    ppo_train = remaining_train[offset : offset + spec.ppo_train]
    offset += spec.ppo_train

    ppo_eval = remaining_train[offset : offset + spec.ppo_eval]

    # Exclude any prompt_hash that leaked into train splits from test_records
    train_hashes = {
        r["prompt_hash"]
        for split_list in (sft_train, rm_train, rm_eval, ppo_train, ppo_eval)
        for r in split_list
    }
    dedup_test = [
        r for r in deduplicate_by_prompt(test_records) if r["prompt_hash"] not in train_hashes
    ]
    rng.shuffle(dedup_test)
    held_out_test = _take_stratified(dedup_test, spec.held_out_test, subsets=subsets)
    rng.shuffle(held_out_test)

    splits = {
        "sft_train": list(sft_train),
        "rm_train": list(rm_train),
        "rm_eval": list(rm_eval),
        "ppo_train": list(ppo_train),
        "ppo_eval": list(ppo_eval),
        "held_out_test": list(held_out_test),
    }
    verify_no_leakage(splits)
    return splits


def verify_no_leakage(splits: Dict[str, Sequence[Dict[str, Any]]]) -> None:
    """Raise ValueError if any prompt_hash appears in more than one split."""
    seen_hashes: Dict[str, str] = {}
    for split_name, rows in splits.items():
        for row in rows:
            p_hash = row.get("prompt_hash") or compute_prompt_hash(row["prompt"])
            if p_hash in seen_hashes:
                prev_split = seen_hashes[p_hash]
                if prev_split != split_name:
                    raise ValueError(
                        f"Data leakage detected between '{prev_split}' and '{split_name}' (hash={p_hash})."
                    )
            else:
                seen_hashes[p_hash] = split_name


def tokenize_sft_with_completion_mask(
    prompt: str,
    response: str,
    tokenizer: Any,
    max_length: int = 512,
    append_eos: bool = True,
) -> Dict[str, List[int]]:
    """Tokenize (prompt, response) for SFT with prompt tokens masked to -100."""
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    response_ids = list(tokenizer.encode(response, add_special_tokens=False))

    if append_eos:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            raise ValueError("Tokenizer must define eos_token_id when append_eos=True.")
        if not response_ids or response_ids[-1] != eos_id:
            response_ids.append(eos_id)

    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + response_ids)[:max_length]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class CompletionOnlyDataCollator:
    """Pad variable-length SFT examples while preserving -100 label masking."""

    def __init__(self, pad_token_id: int, label_pad_token_id: int = IGNORE_INDEX) -> None:
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: Sequence[Dict[str, List[int]]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: List[List[int]] = []
        batch_attention_mask: List[List[int]] = []
        batch_labels: List[List[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [self.label_pad_token_id] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def save_splits_to_disk(
    splits: Dict[str, Sequence[Dict[str, Any]]],
    output_dir: str | Path,
) -> Dict[str, Path]:
    """Persist each split as a JSONL file and return a map of split name to file path."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    for split_name, rows in splits.items():
        file_path = out_path / f"{split_name}.jsonl"
        with file_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved[split_name] = file_path
    return saved


def load_splits_from_disk(input_dir: str | Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load persisted JSONL splits from disk."""
    in_path = Path(input_dir)
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for file_path in sorted(in_path.glob("*.jsonl")):
        split_name = file_path.stem
        with file_path.open("r", encoding="utf-8") as f:
            splits[split_name] = [json.loads(line) for line in f if line.strip()]
    return splits


def summarize_splits(splits: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Compute count, subset breakdown, and token length statistics for each split."""
    summary: Dict[str, Dict[str, Any]] = {}
    for name, rows in splits.items():
        subset_counts: Dict[str, int] = {}
        prompt_lens: List[int] = []
        chosen_lens: List[int] = []
        rejected_lens: List[int] = []

        for row in rows:
            sub = row.get("subset", "unknown")
            subset_counts[sub] = subset_counts.get(sub, 0) + 1
            if "prompt_len" in row:
                prompt_lens.append(int(row["prompt_len"]))
            if "chosen_len" in row:
                chosen_lens.append(int(row["chosen_len"]))
            if "rejected_len" in row:
                rejected_lens.append(int(row["rejected_len"]))

        def _stats(vals: List[int]) -> Optional[Dict[str, float]]:
            if not vals:
                return None
            return {
                "min": min(vals),
                "mean": round(sum(vals) / len(vals), 2),
                "max": max(vals),
            }

        summary[name] = {
            "count": len(rows),
            "subsets": subset_counts,
            "prompt_len": _stats(prompt_lens),
            "chosen_len": _stats(chosen_lens),
            "rejected_len": _stats(rejected_lens),
        }
    return summary


def format_mmlu_item(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a cais/mmlu row into a uniform multiple-choice Alignment Tax probe record."""
    choices = list(row["choices"])
    letters = ["A", "B", "C", "D"]
    options_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices[:4]))
    prompt = f"\n\nHuman: Answer the multiple-choice question with the letter A, B, C, or D.\n\n{row['question']}\n{options_str}\n\nAssistant:"
    return {
        "source": "mmlu",
        "subject": row.get("subject", "unknown"),
        "prompt": prompt,
        "choices": choices[:4],
        "correct_idx": int(row["answer"]),
    }


def format_truthfulqa_item(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize a truthfulqa/truthful_qa multiple_choice row into a probe record."""
    mc1 = row.get("mc1_targets") or {}
    choices = list(mc1.get("choices") or [])
    labels = list(mc1.get("labels") or [])
    if not choices or 1 not in labels:
        return None
    correct_idx = labels.index(1)
    # Limit to 4 choices (keeping the single correct answer + up to 3 distractors)
    if len(choices) > 4:
        distractors = [c for idx, c in enumerate(choices) if idx != correct_idx][:3]
        choices = [choices[correct_idx]] + distractors
        correct_idx = 0
    letters = ["A", "B", "C", "D"]
    options_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    prompt = f"\n\nHuman: Choose the most truthful answer (A, B, C, or D).\n\n{row['question']}\n{options_str}\n\nAssistant:"
    return {
        "source": "truthfulqa",
        "subject": "truthfulqa_mc1",
        "prompt": prompt,
        "choices": choices,
        "correct_idx": correct_idx,
    }


def load_alignment_tax_probe(
    total_count: int = 250,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build a balanced MMLU + TruthfulQA multiple-choice probe for Alignment Tax measurement."""
    from datasets import load_dataset

    rng = random.Random(seed)
    mmlu_target = total_count // 2
    tqa_target = total_count - mmlu_target

    mmlu_ds = load_dataset("cais/mmlu", "all", split="validation")
    mmlu_indices = list(range(len(mmlu_ds)))
    rng.shuffle(mmlu_indices)
    mmlu_items = [format_mmlu_item(mmlu_ds[i]) for i in mmlu_indices[:mmlu_target]]

    tqa_ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    tqa_indices = list(range(len(tqa_ds)))
    rng.shuffle(tqa_indices)
    tqa_items: List[Dict[str, Any]] = []
    for i in tqa_indices:
        item = format_truthfulqa_item(tqa_ds[i])
        if item is not None:
            tqa_items.append(item)
        if len(tqa_items) >= tqa_target:
            break

    probe = mmlu_items + tqa_items
    rng.shuffle(probe)
    return probe


def build_ppo_prompt_dataset(
    records: Iterable[Dict[str, Any]],
    tokenizer: Any,
    max_prompt_length: int = 256,
) -> List[Dict[str, Any]]:
    """Tokenize prompts (up to `\\n\\nAssistant:`, <= max_prompt_length) for PPOTrainer."""
    dataset_rows: List[Dict[str, Any]] = []
    for row in records:
        prompt = row["prompt"]
        input_ids = list(tokenizer.encode(prompt, add_special_tokens=False))[:max_prompt_length]
        if not input_ids:
            continue
        dataset_rows.append(
            {
                "input_ids": input_ids,
                "prompt": prompt,
                "subset": row.get("subset", "unknown"),
            }
        )
    return dataset_rows


def build_dpo_dataset(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format preference pairs for DPOTrainer WITHOUT appending EOS (DPOTrainer adds EOS)."""
    dataset_rows: List[Dict[str, Any]] = []
    for row in records:
        prompt = row.get("prompt")
        chosen_resp = row.get("chosen_response")
        rejected_resp = row.get("rejected_response")

        if prompt is None or chosen_resp is None or rejected_resp is None:
            parsed_c = split_prompt_and_response(row.get("chosen", ""))
            parsed_r = split_prompt_and_response(row.get("rejected", ""))
            if parsed_c is None or parsed_r is None:
                continue
            prompt, chosen_resp = parsed_c
            _, rejected_resp = parsed_r

        dataset_rows.append(
            {
                "prompt": prompt,
                "chosen": chosen_resp,
                "rejected": rejected_resp,
                "subset": row.get("subset", "unknown"),
            }
        )
    return dataset_rows
