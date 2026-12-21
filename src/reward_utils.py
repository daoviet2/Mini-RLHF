"""Tokenizer pad/EOS safety, reward extraction, head initialization, and centering utilities."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Tuple


def ensure_distinct_pad_token(
    tokenizer: Any,
    model: Optional[Any] = None,
    pad_token: str = "<|pad|>",
) -> int:
    """Ensure pad_token_id exists and differs from eos_token_id (critical for Qwen).

    If a new pad token is added and `model` is provided, resizes token embeddings and
    updates `model.config.pad_token_id`.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id.")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None or pad_id == eos_id:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if pad_token in vocab and vocab[pad_token] != eos_id:
            tokenizer.pad_token = pad_token
            tokenizer.pad_token_id = vocab[pad_token]
        else:
            tokenizer.add_special_tokens({"pad_token": pad_token})
            if model is not None and hasattr(model, "resize_token_embeddings"):
                model.resize_token_embeddings(len(tokenizer))
        pad_id = tokenizer.pad_token_id

    if pad_id is None or pad_id == eos_id:
        raise RuntimeError(
            f"Failed to assign distinct pad_token_id (pad_id={pad_id}, eos_id={eos_id})."
        )

    if model is not None and getattr(model, "config", None) is not None:
        model.config.pad_token_id = pad_id

    return int(pad_id)


def find_first_eos_indices(
    input_ids: Any,
    eos_token_id: int,
    attention_mask: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Locate the first EOS token index per sequence (Huang et al., 2024 Detail 12).

    If a sequence does not contain eos_token_id, falls back to the last non-pad index
    and marks `has_eos[i] = False`.

    Returns:
        (indices, has_eos): 1D tensors of shape (batch_size,).
    """
    import torch

    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, L), got shape {tuple(input_ids.shape)}.")

    batch_size, seq_len = input_ids.shape
    is_eos = input_ids == eos_token_id
    if attention_mask is not None:
        is_eos = is_eos & (attention_mask.bool())

    has_eos = is_eos.any(dim=1)
    first_eos_pos = is_eos.int().argmax(dim=1)

    if attention_mask is not None:
        last_valid_pos = torch.clamp(attention_mask.long().sum(dim=1) - 1, min=0)
    else:
        last_valid_pos = torch.full(
            (batch_size,), max(seq_len - 1, 0), dtype=torch.long, device=input_ids.device
        )

    indices = torch.where(has_eos, first_eos_pos, last_valid_pos)
    return indices, has_eos


def extract_eos_rewards(
    logits: Any,
    input_ids: Any,
    eos_token_id: int,
    attention_mask: Optional[Any] = None,
    missing_eos_penalty: Optional[float] = None,
) -> Tuple[Any, Any]:
    """Extract scalar reward at the first EOS token position (Huang et al., 2024 Detail 12 & 13).

    Args:
        logits: Tensor of shape (B, L, 1) or (B, L).
        input_ids: Tensor of shape (B, L).
        eos_token_id: EOS token ID.
        attention_mask: Optional attention mask of shape (B, L).
        missing_eos_penalty: Optional override value (e.g. -1.0) when EOS is absent (Detail 23).

    Returns:
        (rewards, has_eos): 1D tensors of shape (B,).
    """
    import torch

    if logits.ndim == 3 and logits.shape[-1] == 1:
        seq_logits = logits.squeeze(-1)
    elif logits.ndim == 2:
        seq_logits = logits
    else:
        raise ValueError(f"Expected logits shape (B, L, 1) or (B, L), got {tuple(logits.shape)}.")

    indices, has_eos = find_first_eos_indices(
        input_ids=input_ids,
        eos_token_id=eos_token_id,
        attention_mask=attention_mask,
    )
    batch_idx = torch.arange(seq_logits.shape[0], device=seq_logits.device)
    rewards = seq_logits[batch_idx, indices]

    if missing_eos_penalty is not None:
        penalty = torch.tensor(
            float(missing_eos_penalty), dtype=rewards.dtype, device=rewards.device
        )
        rewards = torch.where(has_eos, rewards, penalty)

    return rewards, has_eos


def init_reward_head(model: Any, std_override: Optional[float] = None) -> float:
    """Initialize scalar reward head with N(0, 1 / sqrt(d_model + 1)) (Huang et al., 2024 Detail 11)."""
    import torch

    if not hasattr(model, "score"):
        raise AttributeError("Reward model must have a `.score` linear head.")

    head = model.score
    d_model = head.weight.shape[-1]
    std = float(std_override) if std_override is not None else 1.0 / math.sqrt(d_model + 1)

    with torch.no_grad():
        torch.nn.init.normal_(head.weight, mean=0.0, std=std)
        if getattr(head, "bias", None) is not None:
            torch.nn.init.zeros_(head.bias)

    return std


def apply_zero_mean_centering(model: Any, mean_sft_reward: float) -> float:
    """Shift reward head bias by -mean_sft_reward so SFT demonstrations center near 0."""
    import torch

    if not hasattr(model, "score"):
        raise AttributeError("Reward model must have a `.score` linear head.")

    head = model.score
    with torch.no_grad():
        if getattr(head, "bias", None) is None:
            head.bias = torch.nn.Parameter(
                torch.zeros(
                    head.weight.shape[0],
                    dtype=head.weight.dtype,
                    device=head.weight.device,
                )
            )
        head.bias.sub_(float(mean_sft_reward))
        return float(head.bias.detach().mean().item())


def compute_mean_reward_and_center(
    model: Any,
    dataloader: Iterable[Dict[str, Any]],
    eos_token_id: int,
) -> float:
    """Compute mean EOS reward on an evaluation dataloader and center `model.score.bias`."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    total_reward = 0.0
    total_count = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            rewards, _ = extract_eos_rewards(
                logits=logits,
                input_ids=input_ids,
                eos_token_id=eos_token_id,
                attention_mask=attention_mask,
            )
            total_reward += float(rewards.sum().item())
            total_count += int(rewards.numel())

    if total_count == 0:
        raise ValueError("Dataloader yielded 0 samples for reward centering.")

    mean_reward = total_reward / total_count
    apply_zero_mean_centering(model, mean_reward)
    return mean_reward


def truncate_at_human_marker(text: str, marker: str = "\n\nHuman:") -> str:
    """Truncate generated assistant text if it begins hallucinating a new Human turn."""
    idx = text.find(marker)
    if idx != -1:
        return text[:idx].rstrip()
    return text
