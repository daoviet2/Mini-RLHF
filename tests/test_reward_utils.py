"""Unit tests for src/reward_utils.py (pad/EOS separation, EOS extraction, head init, centering)."""

import math
import unittest

import torch
from torch import nn

from src.reward_utils import (
    apply_zero_mean_centering,
    compute_mean_reward_and_center,
    ensure_distinct_pad_token,
    extract_eos_rewards,
    find_first_eos_indices,
    init_reward_head,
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


if __name__ == "__main__":
    unittest.main()
