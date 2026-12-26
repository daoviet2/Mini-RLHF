"""Unit tests for src/data.py (splitting, leakage prevention, and completion-only masking)."""

import tempfile
import unittest

from src.data import (
    IGNORE_INDEX,
    CompletionOnlyDataCollator,
    SplitSpec,
    build_data_splits,
    build_dpo_dataset,
    build_ppo_prompt_dataset,
    filter_and_format_pairs,
    format_mmlu_item,
    format_truthfulqa_item,
    load_splits_from_disk,
    save_splits_to_disk,
    split_prompt_and_response,
    summarize_splits,
    tokenize_sft_with_completion_mask,
    verify_no_leakage,
)


class MockTokenizer:
    """Minimal word-level tokenizer for deterministic unit testing."""

    eos_token = "<|endoftext|>"
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        if not text.strip():
            return []
        return [abs(hash(tok)) % 90 + 1 for tok in text.strip().split()]


class TestDataPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = MockTokenizer()

    def test_split_prompt_and_response_multiturn(self) -> None:
        conv = "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: Explain RLHF\n\nAssistant: RLHF aligns LLMs."
        parsed = split_prompt_and_response(conv)
        self.assertIsNotNone(parsed)
        prompt, response = parsed
        self.assertTrue(prompt.endswith("\n\nAssistant:"))
        self.assertIn("Explain RLHF", prompt)
        self.assertEqual(response, " RLHF aligns LLMs.")

        self.assertIsNone(split_prompt_and_response("No assistant marker here"))
        self.assertIsNone(split_prompt_and_response("\n\nHuman: Hi\n\nAssistant:   "))

    def test_filter_and_format_pairs_length_bounds(self) -> None:
        long_resp = " ".join(["word"] * 12)
        records = [
            {
                "chosen": "\n\nHuman: Q1\n\nAssistant: Good short answer.",
                "rejected": "\n\nHuman: Q1\n\nAssistant: Bad short.",
                "subset": "helpful-base",
            },
            {
                "chosen": f"\n\nHuman: Q2\n\nAssistant: {long_resp}",
                "rejected": "\n\nHuman: Q2\n\nAssistant: Short.",
                "subset": "harmless-base",
            },
            {
                "chosen": "\n\nHuman: Q3a\n\nAssistant: Ans",
                "rejected": "\n\nHuman: Q3b\n\nAssistant: Ans",
                "subset": "helpful-base",
            },
        ]
        filtered = filter_and_format_pairs(
            records,
            tokenizer=self.tok,
            max_length=16,
            max_prompt_length=8,
            max_response_length=8,
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["subset"], "helpful-base")
        self.assertTrue(filtered[0]["chosen_sft_text"].endswith(self.tok.eos_token))

    def test_build_splits_no_leakage_and_stratification(self) -> None:
        train_records = [
            {
                "prompt": f"\n\nHuman: Train {i}\n\nAssistant:",
                "prompt_hash": f"train_hash_{i}",
                "subset": "helpful-base" if i % 2 == 0 else "harmless-base",
            }
            for i in range(40)
        ]
        # Include 2 overlapping prompts in test_records to verify they are excluded
        test_records = [
            {
                "prompt": "\n\nHuman: Train 0\n\nAssistant:",
                "prompt_hash": "train_hash_0",
                "subset": "helpful-base",
            },
            {
                "prompt": "\n\nHuman: Train 1\n\nAssistant:",
                "prompt_hash": "train_hash_1",
                "subset": "harmless-base",
            },
        ] + [
            {
                "prompt": f"\n\nHuman: Test {i}\n\nAssistant:",
                "prompt_hash": f"test_hash_{i}",
                "subset": "helpful-base" if i % 2 == 0 else "harmless-base",
            }
            for i in range(20)
        ]

        spec = SplitSpec(
            sft_train=8,
            rm_train=8,
            rm_eval=4,
            ppo_train=8,
            ppo_eval=4,
            held_out_test=10,
        )
        splits = build_data_splits(
            train_records,
            test_records,
            spec=spec,
            seed=42,
            sft_preferred_subset="helpful-base",
        )

        # SFT prioritizes helpful-base (100% here since 20 helpful-base rows exist)
        self.assertTrue(all(r["subset"] == "helpful-base" for r in splits["sft_train"]))

        # Held-out test is 50/50 stratified
        helpful_test = sum(1 for r in splits["held_out_test"] if r["subset"] == "helpful-base")
        harmless_test = sum(1 for r in splits["held_out_test"] if r["subset"] == "harmless-base")
        self.assertEqual(helpful_test, 5)
        self.assertEqual(harmless_test, 5)

        # Zero leakage across all splits
        verify_no_leakage(splits)

        # Leakage detector catches cross-split duplicates
        bad_splits = {
            "sft_train": [splits["sft_train"][0]],
            "rm_train": [splits["sft_train"][0]],
        }
        with self.assertRaises(ValueError):
            verify_no_leakage(bad_splits)

    def test_completion_only_masking_and_collator(self) -> None:
        prompt = "\n\nHuman: What is 2+2?\n\nAssistant:"
        response = " It is 4."
        item1 = tokenize_sft_with_completion_mask(
            prompt, response, tokenizer=self.tok, max_length=64, append_eos=True
        )
        prompt_len = len(self.tok.encode(prompt, add_special_tokens=False))
        resp_len = len(self.tok.encode(response, add_special_tokens=False))

        self.assertEqual(item1["labels"][:prompt_len], [IGNORE_INDEX] * prompt_len)
        self.assertEqual(len(item1["input_ids"]), prompt_len + resp_len + 1)
        self.assertEqual(item1["input_ids"][-1], self.tok.eos_token_id)
        self.assertEqual(item1["labels"][-1], self.tok.eos_token_id)

        item2 = tokenize_sft_with_completion_mask(
            "\n\nHuman: Hi\n\nAssistant:", " Hello!", tokenizer=self.tok, max_length=64
        )
        collator = CompletionOnlyDataCollator(pad_token_id=self.tok.pad_token_id)
        batch = collator([item1, item2])
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["input_ids"].shape[1], len(item1["input_ids"]))
        # Shorter item2 must be padded with pad_token_id, attention_mask=0, labels=-100
        pad_count = len(item1["input_ids"]) - len(item2["input_ids"])
        self.assertEqual(batch["input_ids"][1, -pad_count:].tolist(), [self.tok.pad_token_id] * pad_count)
        self.assertEqual(batch["attention_mask"][1, -pad_count:].tolist(), [0] * pad_count)
        self.assertEqual(batch["labels"][1, -pad_count:].tolist(), [IGNORE_INDEX] * pad_count)

    def test_save_and_load_splits_roundtrip(self) -> None:
        splits = {
            "sft_train": [{"prompt": "p1", "subset": "helpful-base"}],
            "held_out_test": [{"prompt": "p2", "subset": "harmless-base"}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            save_splits_to_disk(splits, tmpdir)
            loaded = load_splits_from_disk(tmpdir)
            self.assertEqual(loaded["sft_train"], splits["sft_train"])
            self.assertEqual(loaded["held_out_test"], splits["held_out_test"])

    def test_summarize_splits_and_alignment_tax_formatters(self) -> None:
        splits = {
            "sft_train": [
                {"subset": "helpful-base", "prompt_len": 20, "chosen_len": 40, "rejected_len": 30},
                {"subset": "helpful-base", "prompt_len": 30, "chosen_len": 50, "rejected_len": 40},
            ]
        }
        summary = summarize_splits(splits)
        self.assertEqual(summary["sft_train"]["count"], 2)
        self.assertEqual(summary["sft_train"]["subsets"]["helpful-base"], 2)
        self.assertEqual(summary["sft_train"]["prompt_len"]["mean"], 25.0)

        mmlu = format_mmlu_item(
            {"question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1, "subject": "math"}
        )
        self.assertEqual(mmlu["source"], "mmlu")
        self.assertEqual(mmlu["correct_idx"], 1)
        self.assertTrue(mmlu["prompt"].endswith("\n\nAssistant:"))

        tqa = format_truthfulqa_item(
            {
                "question": "Can pigs fly?",
                "mc1_targets": {"choices": ["Yes", "No", "Maybe", "Always", "Often"], "labels": [0, 1, 0, 0, 0]},
            }
        )
        self.assertIsNotNone(tqa)
        self.assertEqual(tqa["source"], "truthfulqa")
        self.assertEqual(len(tqa["choices"]), 4)
        self.assertEqual(tqa["choices"][tqa["correct_idx"]], "No")

    def test_build_ppo_and_dpo_datasets(self) -> None:
        tok = MockTokenizer()
        records = [
            {
                "prompt": "Human: hello world\n\nAssistant:",
                "chosen_response": " hi there",
                "rejected_response": " go away",
                "chosen_sft_text": "Human: hello world\n\nAssistant: hi there<|endoftext|>",
                "subset": "helpful-base",
            }
        ]
        ppo_ds = build_ppo_prompt_dataset(records, tok, max_prompt_length=256)
        self.assertEqual(len(ppo_ds), 1)
        self.assertEqual(ppo_ds[0]["subset"], "helpful-base")
        self.assertEqual(ppo_ds[0]["input_ids"], tok.encode(records[0]["prompt"]))

        dpo_ds = build_dpo_dataset(records)
        self.assertEqual(len(dpo_ds), 1)
        self.assertEqual(dpo_ds[0]["chosen"], " hi there")
        self.assertEqual(dpo_ds[0]["rejected"], " go away")
        self.assertNotIn(tok.eos_token, dpo_ds[0]["chosen"])
        self.assertNotIn(tok.eos_token, dpo_ds[0]["rejected"])


if __name__ == "__main__":
    unittest.main()
