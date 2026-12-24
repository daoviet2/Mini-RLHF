"""Unit tests for src/plotting.py (headless PNG generation for RM diagnostics)."""

import tempfile
import unittest
from pathlib import Path

from src.plotting import (
    plot_length_vs_reward,
    plot_reward_histogram,
    plot_token_level_reward_logits,
)


class TestPlotting(unittest.TestCase):
    def test_plot_reward_histogram_creates_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hist.png"
            saved = plot_reward_histogram(
                rewards_chosen=[1.2, 2.0, 0.8, 1.5],
                rewards_rejected=[-0.5, 0.1, 0.9, -1.2],
                subsets=["helpful-base", "helpful-base", "harmless-base", "harmless-base"],
                output_path=out_path,
            )
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)

    def test_plot_token_level_reward_logits_creates_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "token_logits.png"
            saved = plot_token_level_reward_logits(
                token_logits=[-3.2, -1.5, -0.8, 1.75, -2.1],
                tokens=["Human:", "Hi", "Assistant:", "<|endoftext|>", "<|pad|>"],
                first_eos_idx=3,
                output_path=out_path,
            )
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)

    def test_plot_length_vs_reward_creates_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "len_vs_rew.png"
            saved = plot_length_vs_reward(
                lengths_chosen=[50, 120, 80, 200],
                rewards_chosen=[0.5, 1.4, 0.9, 2.1],
                lengths_rejected=[40, 100, 150, 60],
                rewards_rejected=[-0.2, 0.3, 0.4, -0.8],
                output_path=out_path,
            )
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
