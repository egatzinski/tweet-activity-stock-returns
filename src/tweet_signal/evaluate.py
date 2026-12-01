"""Out-of-sample evaluation: walk-forward by date, against honest baselines.

Rows from the same date share market conditions, and labels overlap in time (a 7-day return
starting today overlaps tomorrow's). Splitting rows at random therefore lets a model learn
the outcome of the very days it is tested on. :func:`walk_forward_splits` splits on dates
instead: it trains only on dates before the test block and purges training dates whose
return window could reach into the test block.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS: dict[str, Callable[[int], ClassifierMixin]] = {
    "logit": lambda seed: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=20, random_state=seed, n_jobs=1
    ),
}


def walk_forward_splits(
    dates: pd.Series, n_splits: int = 5, purge_days: int = 10
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits over the sorted unique dates.

    The unique dates are cut into ``n_splits + 1`` consecutive blocks; fold *k* tests on
    block *k+1* and trains on all earlier dates, except those within ``purge_days`` calendar
    days of the first test date (their forward-return windows overlap the test period).

    Yields:
        ``(train_idx, test_idx)`` positional indices into ``dates``.
    """
    unique = np.sort(pd.unique(dates))
    if len(unique) < n_splits + 1:
        raise ValueError("not enough distinct dates for the requested number of splits")
    blocks = np.array_split(unique, n_splits + 1)
    values = dates.to_numpy()
    for k in range(1, n_splits + 1):
        test_dates = blocks[k]
        cutoff = test_dates[0] - np.timedelta64(purge_days, "D")
        train_idx = np.flatnonzero(values < cutoff)
        test_idx = np.flatnonzero(np.isin(values, test_dates))
        if len(train_idx) and len(test_idx):
            yield train_idx, test_idx


def random_splits(
    labels: pd.Series, n_splits: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Shuffled stratified K-fold that ignores time; included to show how optimistic it is."""
    yield from StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(
        np.zeros(len(labels)), labels
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


@dataclass(frozen=True)
class EvalResult:
    """Pooled out-of-sample statistics for one model."""

    model: str
    n: int
    accuracy: float
    accuracy_ci: tuple[float, float]
    majority_accuracy: float
    balanced_accuracy: float
    auc: float
    long_short_bps: float
    long_short_t: float
    n_weeks: int

    def as_row(self) -> dict[str, float | str | int]:
        """Flat dict for tables."""
        return {
            "model": self.model,
            "n_test": self.n,
            "accuracy": self.accuracy,
            "acc_ci_low": self.accuracy_ci[0],
            "acc_ci_high": self.accuracy_ci[1],
            "majority_baseline": self.majority_accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "auc": self.auc,
            "long_short_bps": self.long_short_bps,
            "long_short_t_nw": self.long_short_t,
            "n_weeks": self.n_weeks,
        }


def newey_west_t(x: np.ndarray, lags: int) -> float:
    """t-statistic of the mean of ``x`` with Newey-West (Bartlett) HAC standard errors."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return math.nan
    e = x - x.mean()
    var = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        var += 2 * w * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else math.nan


def _long_short(test: pd.DataFrame, prob: np.ndarray, horizon: int) -> tuple[float, float, int]:
    """Long predicted-up / short predicted-down, equal weight within each date.

    Returns the mean per-date return in basis points and a t-statistic computed on
    calendar-week averages with Newey-West lags covering the return horizon. Dates in the
    same week share market news, and multi-day returns of nearby dates overlap, so treating
    dates as independent would overstate significance.
    """
    pos = np.where(prob >= 0.5, 1.0, -1.0)
    pnl = pd.Series(test["fwd_ret"].to_numpy() * pos, index=pd.DatetimeIndex(test["date"]))
    by_date = pnl.groupby(level=0).mean()
    weekly = by_date.groupby(by_date.index.to_period("W")).mean()
    lags = max(1, math.ceil(horizon / 5))
    return float(by_date.mean() * 1e4), newey_west_t(weekly.to_numpy(), lags), len(weekly)


def evaluate(
    data: pd.DataFrame,
    features: Sequence[str],
    splits: Iterator[tuple[np.ndarray, np.ndarray]],
    models: Sequence[str] = ("logit", "random_forest"),
    seed: int = 0,
    horizon: int = 1,
) -> pd.DataFrame:
    """Fit each model on every training fold and score the pooled out-of-sample predictions.

    Also reports the *majority-class* baseline: always predict the most frequent label of
    each training fold. A model is only interesting if it beats that.
    """
    X = data[list(features)].to_numpy(dtype=float)
    y = data["label"].to_numpy()
    preds: dict[str, list[np.ndarray]] = {m: [] for m in models}
    majority, test_rows = [], []
    for train_idx, test_idx in splits:
        maj = int(y[train_idx].mean() >= 0.5)
        majority.append(np.full(len(test_idx), maj))
        test_rows.append(test_idx)
        for m in models:
            model = MODELS[m](seed).fit(X[train_idx], y[train_idx])
            preds[m].append(model.predict_proba(X[test_idx])[:, 1])
    idx = np.concatenate(test_rows)
    y_test = y[idx]
    test = data.iloc[idx]
    maj_acc = float((np.concatenate(majority) == y_test).mean())
    rows = []
    for m in models:
        prob = np.concatenate(preds[m])
        hit = (prob >= 0.5).astype(int) == y_test
        ls, ls_t, n_weeks = _long_short(test, prob, horizon)
        rows.append(
            EvalResult(
                model=m,
                n=len(y_test),
                accuracy=float(hit.mean()),
                accuracy_ci=wilson_interval(int(hit.sum()), len(hit)),
                majority_accuracy=maj_acc,
                balanced_accuracy=float(balanced_accuracy_score(y_test, prob >= 0.5)),
                auc=float(roc_auc_score(y_test, prob)) if len(set(y_test)) == 2 else math.nan,
                long_short_bps=ls,
                long_short_t=ls_t,
                n_weeks=n_weeks,
            ).as_row()
        )
    return pd.DataFrame(rows)
