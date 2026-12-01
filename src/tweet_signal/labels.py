"""Prediction targets for the stock-day panel.

The forward returns (``ret_1d`` ... ``ret_7d``) come with the dataset: the authors define
them as the stock's return over the 1, 2, 3 and 7 days following the tweet date.

Two targets are supported:

* ``raw``: does the stock go up? Mostly a bet on market direction.
* ``excess``: does the stock beat the average of the other stocks in the panel on the same
  date? Removes the common market move, which is the question a cross-sectional (long/short)
  strategy cares about.

Stock-days with an exactly-zero raw return (non-trading days, e.g. weekend tweets) carry
no information about direction and are dropped.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

HORIZONS = (1, 2, 3, 7)
Target = Literal["raw", "excess"]


def add_target(panel: pd.DataFrame, horizon: int, target: Target = "raw") -> pd.DataFrame:
    """Return a copy of ``panel`` with ``fwd_ret`` and binary ``label`` for one horizon."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    ret = panel[f"ret_{horizon}d"]
    out = panel.loc[ret.notna() & (ret != 0)].copy()
    fwd = out[f"ret_{horizon}d"]
    if target == "excess":
        date_mean = fwd.groupby(out["date"]).transform("mean")
        date_n = fwd.groupby(out["date"]).transform("size")
        out = out[date_n >= 2]  # need at least one other stock to compare against
        fwd = (fwd - date_mean).loc[out.index]
    elif target != "raw":
        raise ValueError("target must be 'raw' or 'excess'")
    out["fwd_ret"] = fwd
    out["label"] = (fwd > 0).astype(int)
    return out.reset_index(drop=True)
