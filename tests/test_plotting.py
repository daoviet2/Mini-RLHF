"""Unit tests for src/plotting.py (headless PNG generation for RM diagnostics)."""

import tempfile
import unittest
from pathlib import Path

from src.plotting import (
    plot_length_vs_reward,
    plot_ppo_training_curves,
    plot_reward_histogram,
    plot_reward_vs_sqrt_kl,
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

    def test_plot_ppo_training_curves_and_goodharting_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            curves_path = plot_ppo_training_curves(
                log_history=[
                    {
                        "episode": 64,
                        "objective/rlhf_reward": -0.1,
                        "objective/scores": 0.0,
                        "objective/kl": 0.5,
                        "policy/clipfrac_avg": 0.05,
                        "policy/entropy_avg": 2.1,
                        "val/ratio": 1.0,
                        "response/length": 65.0,
                        "response/eos_rate": 0.9,
                    },
                    {
                        "episode": 128,
                        "objective/rlhf_reward": 0.3,
                        "objective/scores": 0.5,
                        "objective/kl": 2.0,
                        "policy/clipfrac_avg": 0.08,
                        "policy/entropy_avg": 1.9,
                        "val/ratio": 1.02,
                        "response/length": 75.0,
                        "response/eos_rate": 0.92,
                    },
                ],
                output_path=Path(tmpdir) / "ppo_curves.png",
            )
            self.assertTrue(curves_path.exists())
            self.assertGreater(curves_path.stat().st_size, 1000)

            goodhart_path = plot_reward_vs_sqrt_kl(
                points=[
                    {"label": "SFT", "sqrt_kl": 0.0, "proxy_reward": 0.0},
                    {"label": "step-16", "sqrt_kl": 1.2, "proxy_reward": 0.4},
                    {"label": "DPO", "sqrt_kl": 1.5, "proxy_reward": 0.55},
                ],
                output_path=Path(tmpdir) / "goodhart.png",
            )
            self.assertTrue(goodhart_path.exists())
            self.assertGreater(goodhart_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
