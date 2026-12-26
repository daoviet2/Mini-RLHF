"""Tokenizer pad/EOS safety, reward extraction, head initialization, and centering utilities."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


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
        pad_id = tokenizer.pad_token_id

    if pad_id is None or pad_id == eos_id:
        raise RuntimeError(
            f"Failed to assign distinct pad_token_id (pad_id={pad_id}, eos_id={eos_id})."
        )

    if model is not None:
        if hasattr(model, "get_input_embeddings") and hasattr(model, "resize_token_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None and emb.weight.shape[0] < len(tokenizer):
                model.resize_token_embeddings(len(tokenizer))
        elif hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
        if getattr(model, "config", None) is not None:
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

    if seq_logits.shape[0] != input_ids.shape[0] or seq_logits.shape[1] != input_ids.shape[1]:
        raise ValueError(
            f"Per-token logits shape {tuple(seq_logits.shape)} does not match input_ids shape "
            f"{tuple(input_ids.shape)}. For Hugging Face ForSequenceClassification models that "
            "return pooled (B, 1) logits, use compute_per_token_reward_logits()."
        )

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


def compute_per_token_reward_logits(
    model: Any,
    input_ids: Any,
    attention_mask: Optional[Any] = None,
) -> Any:
    """Compute per-token reward logits (B, L, 1) from a sequence classification reward model.

    Hugging Face `*ForSequenceClassification.forward()` pools hidden states and returns (B, 1)
    logits. When a model exposes `base_model_prefix` (e.g. `model` on Qwen2ForSequenceClassification)
    and `.score`, this runs the backbone directly and applies `.score` to all token hidden states.
    """
    prefix = getattr(model, "base_model_prefix", None)
    backbone = getattr(model, prefix, None) if prefix else None
    head = getattr(model, "score", None)

    if backbone is not None and head is not None:
        outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs[0] if not hasattr(outputs, "last_hidden_state") else outputs.last_hidden_state
        return head(hidden_states)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits if hasattr(outputs, "logits") else outputs[0]


def apply_zero_mean_centering(model: Any, mean_sft_reward: float) -> float:
    """Shift reward head bias by -mean_sft_reward so SFT demonstrations center near 0.

    Also records `model.config.reward_mean_offset` so the offset is preserved even for
    architectures whose `.score` head defaults to `bias=False` when reloaded.
    """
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
        if getattr(model, "config", None) is not None:
            prev_offset = float(getattr(model.config, "reward_mean_offset", 0.0) or 0.0)
            model.config.reward_mean_offset = prev_offset + float(mean_sft_reward)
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
            logits = compute_per_token_reward_logits(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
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


def prepare_reward_model_with_peft(
    model: Any,
    tokenizer: Any,
    lora_config: Optional[Any] = None,
    std_override: Optional[float] = None,
    is_quantized: bool = False,
    use_gradient_checkpointing: bool = True,
    peft_fn: Optional[Callable[[Any, Any], Any]] = None,
) -> Tuple[Any, float]:
    """Configure pad_token_id, initialize score head BEFORE PEFT, and optionally apply LoRA.

    Initializing `.score` before wrapping with PEFT (`modules_to_save=['score']`) is
    critical so the trainable `modules_to_save` copy inherits the N(0, 1/sqrt(d_model+1))
    weights rather than uninitialized weights.
    """
    ensure_distinct_pad_token(tokenizer, model=model)

    if is_quantized and lora_config is not None:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gradient_checkpointing
        )
    elif use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    head_std = init_reward_head(model, std_override=std_override)

    if lora_config is not None:
        if peft_fn is None:
            from peft import get_peft_model

            peft_fn = get_peft_model
        model = peft_fn(model, lora_config)

    return model, head_std


def build_reward_model(
    model_name_or_path: str,
    tokenizer: Any,
    quantization_config: Optional[Any] = None,
    lora_config: Optional[Any] = None,
    torch_dtype: Optional[Any] = None,
    device_map: Optional[Any] = None,
    std_override: Optional[float] = None,
    use_gradient_checkpointing: bool = True,
    trust_remote_code: bool = True,
) -> Tuple[Any, float]:
    """Load AutoModelForSequenceClassification(num_labels=1), init score head, and apply LoRA."""
    import torch
    from transformers import AutoModelForSequenceClassification

    if torch_dtype is None:
        torch_dtype = torch.bfloat16
    if device_map is None:
        device_map = {"": 0}

    load_kwargs: Dict[str, Any] = {
        "num_labels": 1,
        "torch_dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, **load_kwargs
    )
    return prepare_reward_model_with_peft(
        model=model,
        tokenizer=tokenizer,
        lora_config=lora_config,
        std_override=std_override,
        is_quantized=quantization_config is not None,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )


def tokenize_preference_pairs(
    records: Iterable[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 512,
    append_eos: bool = True,
) -> List[Dict[str, Any]]:
    """Tokenize (chosen, rejected) pairs with explicit EOS and preserved `subset` labels."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_tok = getattr(tokenizer, "eos_token", None) or ""
    if append_eos and eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id when append_eos=True.")

    tokenized: List[Dict[str, Any]] = []
    for row in records:
        chosen_text = row.get("chosen_sft_text") or row["chosen"]
        rejected_text = row["rejected"]

        if append_eos and eos_tok:
            if not chosen_text.endswith(eos_tok):
                chosen_text = chosen_text + eos_tok
            if not rejected_text.endswith(eos_tok):
                rejected_text = rejected_text + eos_tok

        c_ids = list(tokenizer.encode(chosen_text, add_special_tokens=False))
        r_ids = list(tokenizer.encode(rejected_text, add_special_tokens=False))

        if append_eos:
            if not c_ids or c_ids[-1] != eos_id:
                c_ids.append(eos_id)
            if not r_ids or r_ids[-1] != eos_id:
                r_ids.append(eos_id)

        c_ids = c_ids[:max_length]
        r_ids = r_ids[:max_length]
        if append_eos:
            if c_ids and c_ids[-1] != eos_id:
                c_ids[-1] = eos_id
            if r_ids and r_ids[-1] != eos_id:
                r_ids[-1] = eos_id

        tokenized.append(
            {
                "chosen": chosen_text,
                "rejected": rejected_text,
                "input_ids_chosen": c_ids,
                "attention_mask_chosen": [1] * len(c_ids),
                "input_ids_rejected": r_ids,
                "attention_mask_rejected": [1] * len(r_ids),
                "subset": row.get("subset", "unknown"),
                "chosen_length": len(c_ids),
                "rejected_length": len(r_ids),
            }
        )

    return tokenized


def compute_pairwise_reward_loss(
    rewards_chosen: Any,
    rewards_rejected: Any,
    label_smoothing: float = 0.0,
    margin: Optional[Any] = None,
) -> Any:
    """Compute Bradley-Terry pairwise loss with optional label smoothing.

    loss = -(1 - eps) * logsigmoid(r_c - r_r) - eps * logsigmoid(r_r - r_c)
    """
    import torch.nn.functional as F

    if not (0.0 <= label_smoothing < 0.5):
        raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {label_smoothing}.")

    diff = rewards_chosen - rewards_rejected
    if margin is not None:
        diff = diff - margin

    if label_smoothing == 0.0:
        return -F.logsigmoid(diff).mean()

    loss = -(1.0 - label_smoothing) * F.logsigmoid(diff) - label_smoothing * F.logsigmoid(-diff)
    return loss.mean()


def create_label_smoothed_reward_trainer_class() -> Any:
    """Return a RewardTrainer subclass supporting `label_smoothing` in compute_loss."""
    from trl import RewardTrainer

    class LabelSmoothedRewardTrainer(RewardTrainer):
        def __init__(self, *args: Any, label_smoothing: float = 0.0, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.label_smoothing = float(label_smoothing)

        def compute_loss(
            self,
            model: Any,
            inputs: Dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
        ) -> Any:
            if self.label_smoothing == 0.0:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            rewards_chosen = model(
                input_ids=inputs["input_ids_chosen"],
                attention_mask=inputs["attention_mask_chosen"],
                return_dict=True,
            )["logits"]
            rewards_rejected = model(
                input_ids=inputs["input_ids_rejected"],
                attention_mask=inputs["attention_mask_rejected"],
                return_dict=True,
            )["logits"]

            loss = compute_pairwise_reward_loss(
                rewards_chosen=rewards_chosen,
                rewards_rejected=rewards_rejected,
                label_smoothing=self.label_smoothing,
                margin=inputs.get("margin"),
            )
            if return_outputs:
                return loss, {
                    "rewards_chosen": rewards_chosen,
                    "rewards_rejected": rewards_rejected,
                }
            return loss

    return LabelSmoothedRewardTrainer


def _pearson_and_spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Compute Pearson and Spearman correlation without requiring heavy dependencies."""
    from scipy.stats import pearsonr, spearmanr

    if len(x) < 2:
        return {"pearson_r": 0.0, "spearman_r": 0.0}
    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return {"pearson_r": 0.0, "spearman_r": 0.0}

    p_r = float(pearsonr(x, y).statistic)
    s_r = float(spearmanr(x, y).statistic)
    return {"pearson_r": p_r, "spearman_r": s_r}


def compute_rm_accuracy(
    rewards_chosen: Sequence[float],
    rewards_rejected: Sequence[float],
    subsets: Optional[Sequence[str]] = None,
    lengths_chosen: Optional[Sequence[int]] = None,
    lengths_rejected: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute RM pairwise accuracy (overall + per-subset) and length-reward correlations."""
    n = len(rewards_chosen)
    if n != len(rewards_rejected):
        raise ValueError(
            f"Length mismatch: rewards_chosen ({n}) vs rewards_rejected ({len(rewards_rejected)})."
        )
    if n == 0:
        raise ValueError("Cannot compute RM accuracy on 0 pairs.")

    correct = [1 if float(c) > float(r) else 0 for c, r in zip(rewards_chosen, rewards_rejected)]
    margins = [float(c) - float(r) for c, r in zip(rewards_chosen, rewards_rejected)]

    result: Dict[str, Any] = {
        "overall_accuracy": sum(correct) / n,
        "num_pairs": n,
        "mean_margin": sum(margins) / n,
    }

    if subsets is not None:
        if len(subsets) != n:
            raise ValueError(f"Length mismatch: subsets ({len(subsets)}) vs pairs ({n}).")
        by_subset: Dict[str, Dict[str, Any]] = {}
        grouped: Dict[str, List[int]] = {}
        for sub, ok in zip(subsets, correct):
            grouped.setdefault(str(sub), []).append(ok)
        for sub, vals in sorted(grouped.items()):
            by_subset[sub] = {
                "accuracy": sum(vals) / len(vals),
                "count": len(vals),
            }
        result["by_subset"] = by_subset

    if lengths_chosen is not None and lengths_rejected is not None:
        if len(lengths_chosen) != n or len(lengths_rejected) != n:
            raise ValueError("lengths_chosen and lengths_rejected must match pair count.")
        all_lengths = [float(l) for l in lengths_chosen] + [float(l) for l in lengths_rejected]
        all_rewards = [float(r) for r in rewards_chosen] + [float(r) for r in rewards_rejected]
        corr = _pearson_and_spearman(all_lengths, all_rewards)
        chosen_longer = sum(1 for lc, lr in zip(lengths_chosen, lengths_rejected) if lc > lr) / n
        result["length_correlation"] = {
            "pearson_r": corr["pearson_r"],
            "spearman_r": corr["spearman_r"],
            "chosen_longer_rate": chosen_longer,
        }

    return result


def prepare_value_model_with_peft(
    model: Any,
    tokenizer: Any,
    lora_config: Optional[Any] = None,
    use_gradient_checkpointing: bool = True,
    peft_fn: Optional[Callable[..., Any]] = None,
) -> Any:
    """Configure a zero-mean RM as a PPO Value Model with LoRA (autocast_adapter_dtype=False)."""
    ensure_distinct_pad_token(tokenizer, model=model)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False

    if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if lora_config is not None:
        if peft_fn is None:
            from peft import get_peft_model

            peft_fn = get_peft_model
        model = peft_fn(model, lora_config, autocast_adapter_dtype=False)

    return model


def build_value_model(
    rm_merged_path: str,
    tokenizer: Any,
    quantization_config: Optional[Any] = None,
    lora_config: Optional[Any] = None,
    torch_dtype: Optional[Any] = None,
    device_map: Optional[Any] = None,
    use_gradient_checkpointing: bool = True,
    trust_remote_code: bool = True,
) -> Any:
    """Warm-start PPO Value Model from zero-mean centered `./rm_merged` with LoRA."""
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForSequenceClassification

    if torch_dtype is None:
        torch_dtype = torch.bfloat16
    if device_map is None:
        device_map = {"": 0}

    load_kwargs: Dict[str, Any] = {
        "num_labels": 1,
        "torch_dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    if lora_config is None:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="SEQ_CLS",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["score"],
        )

    value_model = AutoModelForSequenceClassification.from_pretrained(
        rm_merged_path, **load_kwargs
    )
    return prepare_value_model_with_peft(
        model=value_model,
        tokenizer=tokenizer,
        lora_config=lora_config,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
