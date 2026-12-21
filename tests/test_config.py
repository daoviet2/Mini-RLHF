"""Tests for configs/hyperparameters.yaml schema and QLoRA bf16 settings."""

import unittest
from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "hyperparameters.yaml"


class TestConfigSchema(unittest.TestCase):
    def setUp(self) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

    def test_required_top_level_sections(self) -> None:
        expected = {
            "project",
            "paths",
            "model",
            "quantization",
            "lora",
            "data",
            "sft",
            "reward_model",
            "ppo",
            "dpo",
            "evaluation",
        }
        self.assertTrue(expected.issubset(set(self.cfg.keys())))

    def test_qlora_bf16_settings(self) -> None:
        q = self.cfg["quantization"]
        self.assertTrue(q["load_in_4bit"])
        self.assertEqual(q["bnb_4bit_quant_type"], "nf4")
        self.assertTrue(q["bnb_4bit_use_double_quant"])
        self.assertEqual(q["bnb_4bit_compute_dtype"], "bfloat16")
        self.assertTrue(q["bf16"])
        self.assertFalse(q["fp16"])

    def test_data_and_ppo_synchronization(self) -> None:
        d = self.cfg["data"]
        self.assertEqual(self.cfg["project"]["seed"], 42)
        self.assertEqual(d["max_length"], 512)
        self.assertEqual(d["max_prompt_length"] + d["max_response_length"], d["max_length"])
        self.assertTrue(d["preserve_subset_label"])
        self.assertEqual(d["sft_preferred_subset"], "helpful-base")
        self.assertEqual(self.cfg["ppo"]["missing_eos_penalty"], -1.0)
        self.assertIsNone(self.cfg["ppo"]["ref_model"])
        self.assertIsNone(self.cfg["dpo"]["ref_model"])


if __name__ == "__main__":
    unittest.main()
