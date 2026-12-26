"""Unit tests for src/reward_utils.py (pad/EOS separation, EOS extraction, head init, centering)."""

import math
import unittest

import torch
from torch import nn

from src.reward_utils import (
    apply_zero_mean_centering,
    compute_mean_reward_and_center,
    compute_pairwise_reward_loss,
    compute_per_token_reward_logits,
    compute_rm_accuracy,
    ensure_distinct_pad_token,
    extract_eos_rewards,
    find_first_eos_indices,
    init_reward_head,
    prepare_reward_model_with_peft,
    prepare_value_model_with_peft,
    tokenize_preference_pairs,
    truncate_at_human_marker,
)


class MockQwenTokenizer:
    """Simulates Qwen default where pad_token_id == eos_token_id."""

    def __init__(self) -> None:
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = 151643
        self.pad_token = self.eos_token
        self.pad_token_id = self.eos_token_id
        self._vocab = {self.eos_token: self.eos_token_id}

    def get_vocab(self):
        return dict(self._vocab)

    def add_special_tokens(self, spec):
        token = spec["pad_token"]
        if token not in self._vocab:
            self._vocab[token] = 151644
        self.pad_token = token
        self.pad_token_id = self._vocab[token]
        return 1

    def __len__(self) -> int:
        return max(self._vocab.values()) + 1


class MockRewardModel(nn.Module):
    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": None})()
        self.score = nn.Linear(hidden_size, 1, bias=True)
        self.resized_to = None

    def resize_token_embeddings(self, new_num_tokens: int) -> None:
        self.resized_to = new_num_tokens

    def forward(self, input_ids, attention_mask=None):
        # Deterministic hidden states for centering test
        batch_size, seq_len = input_ids.shape
        hidden = torch.ones((batch_size, seq_len, self.score.in_features), dtype=torch.float32)
        logits = self.score(hidden)
        return type("Out", (), {"logits": logits})()


class MockPooledHFRewardModel(nn.Module):
    """Simulates Qwen2ForSequenceClassification returning pooled (B, 1) logits from forward()."""

    base_model_prefix = "model"

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": None})()
        self.score = nn.Linear(hidden_size, 1, bias=False)
        with torch.no_grad():
            self.score.weight.fill_(0.25)
        self.hidden_size = hidden_size

    def model(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        hidden = torch.ones((batch_size, seq_len, self.hidden_size), dtype=torch.float32)
        return type("BackboneOut", (), {"last_hidden_state": hidden})()

    def forward(self, input_ids, attention_mask=None):
        # Returns pooled (B, 1) logits like Qwen2ForSequenceClassification.forward()
        batch_size = input_ids.shape[0]
        pooled = torch.ones((batch_size, 1), dtype=torch.float32)
        return type("Out", (), {"logits": pooled})()


class TestRewardUtils(unittest.TestCase):
    def test_ensure_distinct_pad_token(self) -> None:
        tok = MockQwenTokenizer()
        model = MockRewardModel()
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)

        pad_id = ensure_distinct_pad_token(tok, model=model)
        self.assertNotEqual(pad_id, tok.eos_token_id)
        self.assertEqual(tok.pad_token_id, pad_id)
        self.assertEqual(model.config.pad_token_id, pad_id)
        self.assertEqual(model.resized_to, len(tok))

    def test_extract_first_eos_and_missing_eos_penalty(self) -> None:
        eos_id = 99
        pad_id = 0
        # Row 0: two EOS tokens at idx 2 and 4 -> must pick idx 2
        # Row 1: no EOS, valid length 3 (attention_mask=1,1,1,0,0) -> fallback idx 2 or penalty -1.0
        input_ids = torch.tensor(
            [
                [10, 20, eos_id, 30, eos_id],
                [10, 20, 30, pad_id, pad_id],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 0, 0],
            ],
            dtype=torch.long,
        )
        logits = torch.tensor(
            [
                [[-5.0], [-2.0], [3.5], [-1.0], [9.9]],
                [[-4.0], [-1.0], [2.2], [8.8], [7.7]],
            ],
            dtype=torch.float32,
        )

        indices, has_eos = find_first_eos_indices(input_ids, eos_id, attention_mask)
        self.assertEqual(indices.tolist(), [2, 2])
        self.assertEqual(has_eos.tolist(), [True, False])

        rewards_no_pen, _ = extract_eos_rewards(logits, input_ids, eos_id, attention_mask)
        self.assertAlmostEqual(float(rewards_no_pen[0].item()), 3.5, places=5)
        self.assertAlmostEqual(float(rewards_no_pen[1].item()), 2.2, places=5)

        rewards_pen, _ = extract_eos_rewards(
            logits, input_ids, eos_id, attention_mask, missing_eos_penalty=-1.0
        )
        self.assertAlmostEqual(float(rewards_pen[0].item()), 3.5, places=5)
        self.assertAlmostEqual(float(rewards_pen[1].item()), -1.0, places=5)

    def test_init_reward_head_std(self) -> None:
        model = MockRewardModel(hidden_size=128)
        std = init_reward_head(model)
        expected_std = 1.0 / math.sqrt(128 + 1)
        self.assertAlmostEqual(std, expected_std, places=6)
        self.assertTrue(torch.allclose(model.score.bias, torch.zeros_like(model.score.bias)))

    def test_zero_mean_centering(self) -> None:
        model = MockRewardModel(hidden_size=16)
        with torch.no_grad():
            model.score.weight.fill_(0.25)
            model.score.bias.fill_(1.5)

        # Each row ends with EOS at index 2; raw reward = 16 * 0.25 + 1.5 = 5.5
        batch = {
            "input_ids": torch.tensor([[1, 2, 99, 0], [3, 4, 99, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.long),
        }
        mean_before = compute_mean_reward_and_center(model, [batch], eos_token_id=99)
        self.assertAlmostEqual(mean_before, 5.5, places=5)

        # Re-evaluating after centering should yield mean ~ 0.0
        with torch.no_grad():
            out = model(batch["input_ids"], batch["attention_mask"]).logits
            rewards_after, _ = extract_eos_rewards(
                out, batch["input_ids"], eos_token_id=99, attention_mask=batch["attention_mask"]
            )
        self.assertAlmostEqual(float(rewards_after.mean().item()), 0.0, places=5)

        # Direct apply_zero_mean_centering adjustment
        new_bias = apply_zero_mean_centering(model, 0.5)
        self.assertAlmostEqual(new_bias, -4.5, places=5)

    def test_truncate_at_human_marker(self) -> None:
        text = "Sure, here is the answer.\n\nHuman: Thanks, next question!"
        self.assertEqual(truncate_at_human_marker(text), "Sure, here is the answer.")
        self.assertEqual(truncate_at_human_marker("Clean answer."), "Clean answer.")

    def test_pooled_hf_model_per_token_logits_and_bounds_guard(self) -> None:
        model = MockPooledHFRewardModel(hidden_size=16)
        batch = {
            "input_ids": torch.tensor([[1, 2, 99, 0], [3, 4, 99, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.long),
        }

        # Passing pooled (B, 1) logits with L=4 must raise ValueError instead of silent OOB
        pooled_logits = model(batch["input_ids"], batch["attention_mask"]).logits
        self.assertEqual(tuple(pooled_logits.shape), (2, 1))
        with self.assertRaises(ValueError):
            extract_eos_rewards(
                pooled_logits, batch["input_ids"], eos_token_id=99, attention_mask=batch["attention_mask"]
            )

        # compute_per_token_reward_logits returns (B, L, 1) via backbone + score
        per_token = compute_per_token_reward_logits(
            model, batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        self.assertEqual(tuple(per_token.shape), (2, 4, 1))

        # Mean reward before centering = 16 * 0.25 = 4.0; offset recorded on config
        mean_before = compute_mean_reward_and_center(model, [batch], eos_token_id=99)
        self.assertAlmostEqual(mean_before, 4.0, places=5)
        self.assertAlmostEqual(model.config.reward_mean_offset, 4.0, places=5)

    def test_prepare_reward_model_inits_head_before_peft(self) -> None:
        tok = MockQwenTokenizer()
        model = MockRewardModel(hidden_size=128)
        # Set sentinel weights so we detect if PEFT cloned pre-init weights
        with torch.no_grad():
            model.score.weight.fill_(99.0)
            model.score.bias.fill_(99.0)

        def mock_peft_fn(base_model, lora_cfg):
            # Simulate PEFT modules_to_save=['score'] copying current score weights
            saved_copy = nn.Linear(base_model.score.in_features, 1, bias=True)
            with torch.no_grad():
                saved_copy.weight.copy_(base_model.score.weight)
                saved_copy.bias.copy_(base_model.score.bias)
            return type(
                "MockPeftModel",
                (),
                {
                    "base_model": base_model,
                    "config": base_model.config,
                    "modules_to_save": {"score": saved_copy},
                },
            )()

        wrapped, std = prepare_reward_model_with_peft(
            model=model,
            tokenizer=tok,
            lora_config={"r": 16, "modules_to_save": ["score"]},
            is_quantized=False,
            use_gradient_checkpointing=False,
            peft_fn=mock_peft_fn,
        )
        expected_std = 1.0 / math.sqrt(128 + 1)
        self.assertAlmostEqual(std, expected_std, places=6)
        self.assertNotEqual(wrapped.config.pad_token_id, tok.eos_token_id)
        copied_score = wrapped.modules_to_save["score"]
        self.assertTrue(torch.allclose(copied_score.bias, torch.zeros_like(copied_score.bias)))
        self.assertLess(float(copied_score.weight.abs().max().item()), 1.0)

    def test_tokenize_preference_pairs_eos_and_subset(self) -> None:
        class SimpleTok(MockQwenTokenizer):
            def encode(self, text, add_special_tokens=False):
                return [i + 1 for i, _ in enumerate(text.split())]

        tok = SimpleTok()
        records = [
            {
                "chosen": "Human: hi\n\nAssistant: hello world",
                "rejected": "Human: hi\n\nAssistant: bad",
                "subset": "helpful-base",
            },
            {
                "chosen": "Human: harm\n\nAssistant: cannot do",
                "rejected": "Human: harm\n\nAssistant: sure",
                "subset": "harmless-base",
            },
        ]
        out = tokenize_preference_pairs(records, tok, max_length=16, append_eos=True)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["subset"], "helpful-base")
        self.assertEqual(out[1]["subset"], "harmless-base")
        for item in out:
            self.assertEqual(item["input_ids_chosen"][-1], tok.eos_token_id)
            self.assertEqual(item["input_ids_rejected"][-1], tok.eos_token_id)
            self.assertEqual(item["chosen_length"], len(item["input_ids_chosen"]))
            self.assertEqual(item["rejected_length"], len(item["input_ids_rejected"]))

    def test_compute_pairwise_reward_loss_label_smoothing(self) -> None:
        r_c = torch.tensor([[2.0], [1.0]], dtype=torch.float32)
        r_r = torch.tensor([[0.5], [1.5]], dtype=torch.float32)

        loss_0 = compute_pairwise_reward_loss(r_c, r_r, label_smoothing=0.0)
        expected_0 = -torch.nn.functional.logsigmoid(r_c - r_r).mean()
        self.assertAlmostEqual(float(loss_0.item()), float(expected_0.item()), places=6)

        eps = 0.1
        loss_smooth = compute_pairwise_reward_loss(r_c, r_r, label_smoothing=eps)
        expected_smooth = (
            -(1.0 - eps) * torch.nn.functional.logsigmoid(r_c - r_r)
            - eps * torch.nn.functional.logsigmoid(r_r - r_c)
        ).mean()
        self.assertAlmostEqual(float(loss_smooth.item()), float(expected_smooth.item()), places=6)

        with self.assertRaises(ValueError):
            compute_pairwise_reward_loss(r_c, r_r, label_smoothing=0.5)

    def test_compute_rm_accuracy_subsets_and_length_corr(self) -> None:
        rewards_chosen = [2.0, 3.0, 0.5, 4.0]
        rewards_rejected = [1.0, 1.0, 1.5, 2.0]
        subsets = ["helpful-base", "helpful-base", "harmless-base", "harmless-base"]
        lengths_chosen = [20, 30, 10, 40]
        lengths_rejected = [10, 15, 25, 10]

        metrics = compute_rm_accuracy(
            rewards_chosen=rewards_chosen,
            rewards_rejected=rewards_rejected,
            subsets=subsets,
            lengths_chosen=lengths_chosen,
            lengths_rejected=lengths_rejected,
        )
        self.assertAlmostEqual(metrics["overall_accuracy"], 0.75, places=6)
        self.assertAlmostEqual(metrics["by_subset"]["helpful-base"]["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(metrics["by_subset"]["harmless-base"]["accuracy"], 0.5, places=6)
        self.assertGreater(metrics["length_correlation"]["pearson_r"], 0.5)
        self.assertAlmostEqual(metrics["length_correlation"]["chosen_longer_rate"], 0.75, places=6)

    def test_prepare_value_model_with_peft(self) -> None:
        tok = MockQwenTokenizer()
        model = MockRewardModel(hidden_size=16)
        model.config.use_cache = True
        calls = {}

        def mock_enable_grads():
            calls["input_grads"] = True

        model.enable_input_require_grads = mock_enable_grads

        def mock_peft_fn(base_model, lora_cfg, **kwargs):
            calls["autocast_adapter_dtype"] = kwargs.get("autocast_adapter_dtype")
            return base_model

        out = prepare_value_model_with_peft(
            model=model,
            tokenizer=tok,
            lora_config={"r": 16},
            use_gradient_checkpointing=False,
            peft_fn=mock_peft_fn,
        )
        self.assertFalse(out.config.use_cache)
        self.assertNotEqual(out.config.pad_token_id, tok.eos_token_id)
        self.assertTrue(calls.get("input_grads"))
        self.assertIs(calls.get("autocast_adapter_dtype"), False)


if __name__ == "__main__":
    unittest.main()
