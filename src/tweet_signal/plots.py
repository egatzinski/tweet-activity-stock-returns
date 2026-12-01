"""Figures summarising a results table from :func:`tweet_signal.pipeline.full_report`."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GROUP_STYLE = {
    "tweets": ("#1f77b4", "tweet features only"),
    "market": ("#ff7f0e", "volatility only (no tweets)"),
    "all": ("#2ca02c", "all features"),
}


def plot_edges(results: pd.DataFrame, model: str = "logit") -> plt.Figure:
    """Out-of-sample accuracy minus the majority-class baseline, with 95% intervals.

    One panel per target (raw / excess return), walk-forward splits only.
    """
    wf = results[(results["split"] == "walk_forward") & (results["model"] == model)]
    targets = ["raw", "excess"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    offsets = {"tweets": -0.2, "market": 0.0, "all": 0.2}
    for ax, target in zip(axes, targets, strict=True):
        sub = wf[wf["target"] == target]
        for group, (color, label) in GROUP_STYLE.items():
            g = sub[sub["features"] == group].sort_values("horizon")
            x = range(len(g))
            edge = g["accuracy"] - g["majority_baseline"]
            lo = g["accuracy"] - g["acc_ci_low"]
            hi = g["acc_ci_high"] - g["accuracy"]
            ax.errorbar(
                [i + offsets[group] for i in x],
                edge,
                yerr=[lo, hi],
                fmt="o",
                color=color,
                label=label,
                capsize=3,
            )
            ax.set_xticks(list(x), [f"{h}d" for h in g["horizon"]])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{target} return direction")
        ax.set_xlabel("forward-return horizon")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("accuracy - majority baseline")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Walk-forward out-of-sample edge ({model}); bars = 95% Wilson interval")
    fig.tight_layout()
    return fig
