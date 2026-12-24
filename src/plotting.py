"""Diagnostic plotting utilities for Reward Model and RLHF analysis (headless Agg)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent_dir(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_reward_histogram(
    rewards_chosen: Sequence[float],
    rewards_rejected: Sequence[float],
    subsets: Optional[Sequence[str]] = None,
    output_path: str | Path = "results/charts/rm_reward_histogram.png",
    bins: int = 30,
    title: str = "Reward Distribution: Chosen vs. Rejected",
) -> Path:
    """Plot overlapping histograms of chosen vs. rejected rewards (overall and per-subset)."""
    c_arr = np.asarray(rewards_chosen, dtype=float)
    r_arr = np.asarray(rewards_rejected, dtype=float)
    if c_arr.shape != r_arr.shape or c_arr.size == 0:
        raise ValueError("rewards_chosen and rewards_rejected must be non-empty and equal length.")

    panels: List[tuple[str, np.ndarray, np.ndarray]] = [("Overall", c_arr, r_arr)]
    if subsets is not None:
        if len(subsets) != len(c_arr):
            raise ValueError("subsets length must match rewards length.")
        sub_arr = np.asarray([str(s) for s in subsets])
        for sub_name in sorted(set(sub_arr.tolist())):
            mask = sub_arr == sub_name
            panels.append((sub_name, c_arr[mask], r_arr[mask]))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.2), squeeze=False)
    for ax, (panel_title, c_vals, r_vals) in zip(axes[0], panels):
        acc = float(np.mean(c_vals > r_vals))
        margin = float(np.mean(c_vals - r_vals))
        ax.hist(c_vals, bins=bins, alpha=0.55, label=f"Chosen (mean={c_vals.mean():.2f})", color="#2ca02c")
        ax.hist(r_vals, bins=bins, alpha=0.55, label=f"Rejected (mean={r_vals.mean():.2f})", color="#d62728")
        ax.axvline(float(c_vals.mean()), color="#1b6e1b", linestyle="--", linewidth=1.2)
        ax.axvline(float(r_vals.mean()), color="#8f1a1a", linestyle="--", linewidth=1.2)
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0)
        ax.set_title(f"{panel_title}\nAcc={acc:.1%} | Margin={margin:+.2f}")
        ax.set_xlabel("Reward Score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()

    out = _ensure_parent_dir(output_path)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_token_level_reward_logits(
    token_logits: Sequence[float],
    tokens: Optional[Sequence[str]] = None,
    first_eos_idx: Optional[int] = None,
    output_path: str | Path = "results/charts/rm_token_level_logits.png",
    title: str = "Token-Level Reward Logits (Huang et al., 2024 Detail 13)",
) -> Path:
    """Plot per-token reward logits and highlight the first EOS extraction position."""
    logits_arr = np.asarray(token_logits, dtype=float)
    if logits_arr.ndim != 1 or logits_arr.size == 0:
        raise ValueError("token_logits must be a non-empty 1D sequence.")

    positions = np.arange(len(logits_arr))
    fig, ax = plt.subplots(figsize=(max(7.5, min(14.0, len(logits_arr) * 0.22)), 4.2))

    ax.plot(positions, logits_arr, marker="o", markersize=3.5, linewidth=1.4, color="#1f77b4", label="Token logit")
    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)

    if first_eos_idx is not None:
        if not (0 <= first_eos_idx < len(logits_arr)):
            raise ValueError(f"first_eos_idx={first_eos_idx} out of bounds for length {len(logits_arr)}.")
        eos_val = float(logits_arr[first_eos_idx])
        ax.axvline(first_eos_idx, color="#d62728", linestyle="--", linewidth=1.4)
        ax.scatter(
            [first_eos_idx],
            [eos_val],
            color="#d62728",
            s=90,
            zorder=5,
            label=f"First EOS (pos={first_eos_idx}, r={eos_val:.3f})",
        )

    if tokens is not None and len(tokens) == len(logits_arr):
        step = max(1, len(tokens) // 25)
        tick_pos = list(range(0, len(tokens), step))
        if first_eos_idx is not None and first_eos_idx not in tick_pos:
            tick_pos.append(first_eos_idx)
            tick_pos.sort()
        tick_labels = [repr(tokens[i])[1:-1][:12] for i in tick_pos]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    else:
        ax.set_xlabel("Token Position")

    ax.set_ylabel("Reward Logit")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = _ensure_parent_dir(output_path)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_length_vs_reward(
    lengths_chosen: Sequence[int],
    rewards_chosen: Sequence[float],
    lengths_rejected: Sequence[int],
    rewards_rejected: Sequence[float],
    pearson_r: Optional[float] = None,
    spearman_r: Optional[float] = None,
    output_path: str | Path = "results/charts/rm_length_vs_reward.png",
    title: str = "Response Length vs. Reward Score (Length Bias Check)",
) -> Path:
    """Scatter plot of token length vs. reward score with linear trendline and correlations."""
    lc = np.asarray(lengths_chosen, dtype=float)
    rc = np.asarray(rewards_chosen, dtype=float)
    lr = np.asarray(lengths_rejected, dtype=float)
    rr = np.asarray(rewards_rejected, dtype=float)
    if not (lc.shape == rc.shape == lr.shape == rr.shape) or lc.size == 0:
        raise ValueError("All length and reward sequences must be non-empty and equal length.")

    all_len = np.concatenate([lc, lr])
    all_rew = np.concatenate([rc, rr])

    if pearson_r is None or spearman_r is None:
        from scipy.stats import pearsonr, spearmanr

        if len(set(all_len.tolist())) > 1 and len(set(all_rew.tolist())) > 1:
            pearson_r = float(pearsonr(all_len, all_rew).statistic)
            spearman_r = float(spearmanr(all_len, all_rew).statistic)
        else:
            pearson_r = 0.0
            spearman_r = 0.0

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.scatter(lc, rc, alpha=0.45, s=18, color="#2ca02c", label="Chosen")
    ax.scatter(lr, rr, alpha=0.45, s=18, color="#d62728", label="Rejected")

    if len(set(all_len.tolist())) > 1:
        slope, intercept = np.polyfit(all_len, all_rew, 1)
        x_line = np.linspace(float(all_len.min()), float(all_len.max()), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#1f77b4", linewidth=1.6, label="Linear fit")

    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Sequence Length (tokens)")
    ax.set_ylabel("Reward Score")
    ax.set_title(f"{title}\nPearson r={pearson_r:+.3f} | Spearman r={spearman_r:+.3f}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = _ensure_parent_dir(output_path)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
