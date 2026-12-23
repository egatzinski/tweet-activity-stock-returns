"""End-to-end experiments: load -> features -> targets -> evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from tweet_signal.data import download, read_release
from tweet_signal.evaluate import evaluate, random_splits, walk_forward_splits
from tweet_signal.features import FEATURE_GROUPS, feature_columns, pos_shares
from tweet_signal.labels import HORIZONS, Target, add_target

log = logging.getLogger(__name__)


def load_tweets(cache_dir: str | Path = "data", with_pos: bool = False) -> pd.DataFrame:
    """Download (if needed) and parse the tweets; optionally add cached POS shares."""
    tweets = read_release(download(cache_dir))
    if with_pos:
        # "utf8": caches named pos_shares.csv were tagged from wrongly decoded text.
        cache = Path(cache_dir) / "pos_shares_utf8.csv"
        if cache.exists():
            pos = pd.read_csv(cache)
        else:
            log.info("POS-tagging %d tweets with spaCy (one-off, cached)", len(tweets))
            pos = pos_shares(tweets["tweet"])
            pos.to_csv(cache, index=False)
        if len(pos) != len(tweets):
            raise ValueError("cached POS shares do not match the tweets; delete the cache")
        tweets = pd.concat([tweets, pos], axis=1)
    return tweets


def run_experiment(
    panel: pd.DataFrame,
    horizon: int,
    target: Target = "raw",
    split: str = "walk_forward",
    use_pos: bool = False,
    n_splits: int = 5,
    seed: int = 0,
    group: str = "all",
) -> pd.DataFrame:
    """Evaluate all models for one horizon/target/split/feature-group combination."""
    data = add_target(panel, horizon, target)
    features = feature_columns(data, use_pos, group)
    data = data.dropna(subset=features).reset_index(drop=True)  # 2 stock-days lack vol_30d
    if split == "walk_forward":
        splits = walk_forward_splits(data["date"], n_splits=n_splits, purge_days=horizon + 7)
    elif split == "random":
        splits = random_splits(data["label"], n_splits=n_splits, seed=seed)
    else:
        raise ValueError("split must be 'walk_forward' or 'random'")
    res = evaluate(data, features, splits, seed=seed, horizon=horizon)
    res.insert(0, "features", group)
    res.insert(0, "split", split)
    res.insert(0, "target", target)
    res.insert(0, "horizon", horizon)
    return res


def full_report(panel: pd.DataFrame, use_pos: bool = False, seed: int = 0) -> pd.DataFrame:
    """Walk-forward results for every horizon x target x feature group.

    Also runs the random-split comparison (all features, raw target) to show how much a
    time-ignoring split flatters the models.
    """
    parts = [
        run_experiment(panel, h, t, "walk_forward", use_pos, seed=seed, group=g)
        for g in FEATURE_GROUPS
        for t in ("raw", "excess")
        for h in HORIZONS
    ]
    parts += [run_experiment(panel, h, "raw", "random", use_pos, seed=seed) for h in HORIZONS]
    return pd.concat(parts, ignore_index=True)
