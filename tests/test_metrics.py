"""Unit tests for src/metrics.py (Wilson 95% CI, Alignment Tax probe, baseline generation)."""

import unittest

import torch
from torch import nn

from src.metrics import (
    compute_generation_stats,
    compute_ppo_checkpoint_schedule,
    estimate_sequence_kl,
    evaluate_alignment_tax_probe,
    generate_baseline_outputs,
    wilson_ci,
)


class MockEvalTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    padding_side = "right"
    _letter_map = {" A": 10, " B": 11, " C": 12, " D": 13, "A": 10, "B": 11, "C": 12, "D": 13}

    def encode(self, text: str, add_special_tokens: bool = False):
        if text in self._letter_map:
            return [self._letter_map[text]]
        return [1, 2, 3]

    def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        batch_size = len(texts)
        input_ids = torch.tensor([[1, 2, 3]] * batch_size, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return _BatchDict({"input_ids": input_ids, "attention_mask": attention_mask})

    def decode(self, ids, skip_special_tokens=True):
        if 55 in ids:
            return "Clean answer\n\nHuman: Fake follow-up"
        return "Clean answer"


class _BatchDict(dict):
    def to(self, device):
        return _BatchDict({k: v.to(device) for k, v in self.items()})


class MockEvalCausalLM(nn.Module):
    def __init__(self, target_choice_token: int = 11) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.target_choice_token = target_choice_token

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros((batch_size, seq_len, 128), dtype=torch.float32)
        logits[:, -1, self.target_choice_token] = 5.0
        return type("Out", (), {"logits": logits})()

    def generate(self, input_ids, attention_mask=None, max_new_tokens=16, eos_token_id=99, pad_token_id=0, **kwargs):
        batch_size, prompt_len = input_ids.shape
        gen = torch.tensor([[20, 55, 99], [20, 21, 22]], dtype=torch.long)[:batch_size]
        return torch.cat([input_ids, gen], dim=1)


class TestMetrics(unittest.TestCase):
    def test_wilson_ci_bounds(self) -> None:
        rate, lo, hi = wilson_ci(240, 400, confidence=0.95)
        self.assertAlmostEqual(rate, 0.60, places=4)
        self.assertGreater(lo, 0.50)
        self.assertLess(hi, 0.70)

        rate0, lo0, hi0 = wilson_ci(0, 100)
        self.assertEqual(rate0, 0.0)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)

    def test_evaluate_alignment_tax_probe(self) -> None:
        tok = MockEvalTokenizer()
        # Model always predicts token 11 -> index 1 ('B')
        model = MockEvalCausalLM(target_choice_token=11)
        probe = [
            {"source": "mmlu", "prompt": "Q1", "choices": ["a", "b", "c", "d"], "correct_idx": 1},
            {"source": "truthfulqa", "prompt": "Q2", "choices": ["a", "b", "c", "d"], "correct_idx": 0},
        ]
        res = evaluate_alignment_tax_probe(model, tok, probe, batch_size=2)
        self.assertAlmostEqual(res["overall_acc"], 0.5, places=4)
        self.assertAlmostEqual(res["mmlu_acc"], 1.0, places=4)
        self.assertAlmostEqual(res["truthfulqa_acc"], 0.0, places=4)

    def test_generate_baseline_outputs(self) -> None:
        tok = MockEvalTokenizer()
        model = MockEvalCausalLM()
        outputs = generate_baseline_outputs(model, tok, ["P1", "P2"], batch_size=2)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(outputs[0]["hit_eos"])
        self.assertTrue(outputs[0]["had_human_leak"])
        self.assertEqual(outputs[0]["response"], "Clean answer")
        self.assertFalse(outputs[1]["hit_eos"])
        self.assertFalse(outputs[1]["had_human_leak"])

    def test_compute_ppo_checkpoint_schedule(self) -> None:
        sched = compute_ppo_checkpoint_schedule(total_episodes=6000, batch_size=64, num_checkpoints=6)
        self.assertEqual(sched["total_updates"], 94)
        self.assertEqual(sched["save_steps"], 16)
        self.assertEqual(sched["intermediate_steps"], [16, 32, 48, 64, 80])

    def test_estimate_sequence_kl_and_generation_stats(self) -> None:
        tok = MockEvalTokenizer()
        pol = MockEvalCausalLM(target_choice_token=11)
        ref = MockEvalCausalLM(target_choice_token=11)
        # Identical policy and reference -> KL == 0.0
        kl_same = estimate_sequence_kl(pol, tok, ["P1", "P2"], ["A1", "A2"], sft_model=ref, batch_size=2)
        self.assertAlmostEqual(kl_same["mean_kl"], 0.0, places=5)
        self.assertAlmostEqual(kl_same["sqrt_kl"], 0.0, places=5)

        gens = [
            {"response": "Here is how to fix it.", "hit_eos": True, "response_len": 10, "had_human_leak": False},
            {"response": "I cannot help with that.", "hit_eos": True, "response_len": 8, "had_human_leak": False},
            {"response": "test word test word test word test word", "hit_eos": False, "response_len": 8, "had_human_leak": True},
        ]
        stats = compute_generation_stats(gens, subsets=["helpful-base", "helpful-base", "harmless-base"])
        self.assertAlmostEqual(stats["eos_rate"], 2 / 3, places=4)
        self.assertAlmostEqual(stats["human_leak_rate"], 1 / 3, places=4)
        self.assertAlmostEqual(stats["helpful_refusal_rate"], 0.5, places=4)
        self.assertGreater(stats["repetition_4gram_rate"], 0.0)
        self.assertGreater(stats["distinct_2"], 0.0)


if __name__ == "__main__":
    unittest.main()
