"""Tweet-level text features and the stock-day panel used for prediction.

The unit of analysis is a (stock, date) pair: all tweets about one company on one day are
aggregated into a feature vector, and the target is that stock's return over the following
1, 2, 3 or 7 days (see :mod:`tweet_signal.labels`).

Every feature is computable at the close of the tweet day. Tweet-volume surprise uses only
*earlier* dates of the same stock.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

POS_TAGS = ("NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "PRON")

BASE_FEATURES = (
    "log_tweets",
    "tweet_surprise",
    "words_mean",
    "chars_mean",
    "retweet_share",
    "hashtags_mean",
    "lstm_positive_share",
    "textblob_mean",
    "textblob_positive_share",
    "vol_10d",
    "vol_30d",
)
POS_FEATURES = tuple(f"pos_{t.lower()}_share" for t in POS_TAGS)
MARKET_FEATURES = ("vol_10d", "vol_30d")
TWEET_FEATURES = tuple(f for f in BASE_FEATURES if f not in MARKET_FEATURES)
FEATURE_GROUPS = ("all", "tweets", "market")


def tweet_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple per-tweet text statistics to a frame with a ``tweet`` column."""
    text = df["tweet"].fillna("")
    clean = text.str.replace(r"(?:@|https?://)\S+", "", regex=True)
    return df.assign(
        n_words=clean.str.split().str.len().fillna(0),
        n_chars=clean.str.len(),
        is_retweet=text.str.startswith("RT ").astype(float),
        n_hashtags=text.str.count(r"#\w+"),
    )


def pos_shares(texts: Iterable[str], batch_size: int = 512) -> pd.DataFrame:
    """Share of tokens per part-of-speech tag for each text, using spaCy ``en_core_web_sm``.

    Requires the optional ``nlp`` extra (``pip install -e ".[nlp]"``).
    """
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    rows = []
    for doc in nlp.pipe((str(t) for t in texts), batch_size=batch_size):
        counts = Counter(tok.pos_ for tok in doc if not tok.is_space)
        total = max(sum(counts.values()), 1)
        rows.append({f"pos_{t.lower()}_share": counts.get(t, 0) / total for t in POS_TAGS})
    return pd.DataFrame(rows)


def stock_day_panel(tweets: pd.DataFrame, min_tweets: int = 1) -> pd.DataFrame:
    """Aggregate tweets to one row per (stock, date) with features and forward returns.

    Args:
        tweets: parsed tweets (see :func:`tweet_signal.data.read_release`), optionally with
            ``pos_*_share`` columns from :func:`pos_shares`.
        min_tweets: drop stock-days with fewer tweets (sentiment averages are noisy).
    """
    t = tweet_features(tweets)
    t = t.assign(
        lstm_positive=(t["lstm_polarity"] > 0).astype(float),
        textblob_positive=(t["textblob_polarity"] > 0).astype(float),
    )
    agg = {
        "n_tweets": ("tweet", "size"),
        "words_mean": ("n_words", "mean"),
        "chars_mean": ("n_chars", "mean"),
        "retweet_share": ("is_retweet", "mean"),
        "hashtags_mean": ("n_hashtags", "mean"),
        "lstm_positive_share": ("lstm_positive", "mean"),
        "textblob_mean": ("textblob_polarity", "mean"),
        "textblob_positive_share": ("textblob_positive", "mean"),
        "vol_10d": ("vol_10d", "first"),
        "vol_30d": ("vol_30d", "first"),
        "ret_1d": ("ret_1d", "first"),
        "ret_2d": ("ret_2d", "first"),
        "ret_3d": ("ret_3d", "first"),
        "ret_7d": ("ret_7d", "first"),
    }
    agg.update({c: (c, "mean") for c in POS_FEATURES if c in t.columns})
    panel = t.groupby(["stock", "date"]).agg(**agg).reset_index().sort_values(["stock", "date"])
    panel["log_tweets"] = np.log(panel["n_tweets"])
    # Tweet-volume surprise: today's count vs. the stock's average count on *earlier* dates.
    prior_mean = panel.groupby("stock")["log_tweets"].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    panel["tweet_surprise"] = (panel["log_tweets"] - prior_mean).fillna(0.0)
    panel = panel[panel["n_tweets"] >= min_tweets]
    return panel.reset_index(drop=True)


def feature_columns(panel: pd.DataFrame, use_pos: bool = False, group: str = "all") -> list[str]:
    """Feature names for a group, checked against ``panel``.

    Groups: ``tweets`` (activity, text and sentiment, plus POS shares if ``use_pos``),
    ``market`` (the stock's trailing 10/30-day volatility, no tweet information) and ``all``.
    """
    pos = POS_FEATURES if use_pos else ()
    if group == "all":
        cols: Sequence[str] = BASE_FEATURES + pos
    elif group == "tweets":
        cols = TWEET_FEATURES + pos
    elif group == "market":
        cols = MARKET_FEATURES
    else:
        raise ValueError(f"group must be one of {FEATURE_GROUPS}")
    missing = [c for c in cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing features: {missing}")
    return list(cols)
