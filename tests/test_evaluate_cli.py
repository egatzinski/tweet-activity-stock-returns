from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tweet_signal.cli import main
from tweet_signal.evaluate import evaluate, random_splits, walk_forward_splits, wilson_interval


def synthetic(n_dates: int = 60, n_stocks: int = 20, informative: bool = True, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-01-01", periods=n_dates, freq="7D")
    rows = []
    for d in dates:
        for s in range(n_stocks):
            x = rng.normal()
            ret = (0.01 * x if informative else 0.0) + rng.normal(0, 0.01)
            rows.append({"date": d, "stock": s, "x": x, "noise": rng.normal(), "fwd_ret": ret})
    df = pd.DataFrame(rows)
    df["label"] = (df["fwd_ret"] > 0).astype(int)
    return df


def test_walk_forward_trains_only_on_the_past_with_purge():
    df = synthetic()
    folds = list(walk_forward_splits(df["date"], n_splits=5, purge_days=10))
    assert len(folds) == 5
    for train, test in folds:
        first_test = df["date"].iloc[test].min()
        assert df["date"].iloc[train].max() < first_test - pd.Timedelta(days=10) + pd.Timedelta(
            days=1
        )
        assert not set(df["date"].iloc[train]) & set(df["date"].iloc[test])
    tested = np.concatenate([t for _, t in folds])
    assert len(np.unique(tested)) == len(tested)  # each row tested at most once


def test_walk_forward_needs_enough_dates():
    with pytest.raises(ValueError):
        list(walk_forward_splits(pd.Series(pd.to_datetime(["2017-01-01"] * 3)), n_splits=5))


def test_random_splits_cover_all_rows():
    df = synthetic(n_dates=10)
    tested = np.concatenate([t for _, t in random_splits(df["label"], 5)])
    assert sorted(tested) == list(range(len(df)))


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_evaluate_finds_real_signal_and_not_fake_one():
    good = evaluate(synthetic(), ["x"], walk_forward_splits(synthetic()["date"]))
    assert (good["auc"] > 0.7).all()
    assert (good["accuracy"] > good["majority_baseline"] + 0.1).all()
    assert (good["long_short_t_nw"] > 3).all()
    df = synthetic(informative=False)
    bad = evaluate(df, ["noise"], walk_forward_splits(df["date"]))
    assert (bad["auc"].between(0.4, 0.6)).all()


def test_cli_run_and_report(release_file, tmp_path, capsys):
    data_dir = str(release_file.parent)
    assert main(["run", "--data-dir", data_dir, "--horizon", "1"]) == 0
    out = capsys.readouterr().out
    assert "480 tweets -> 160 stock-days" in out and "logit" in out
    report = tmp_path / "out" / "r.csv"
    assert main(["report", "--data-dir", data_dir, "--out", str(report)]) == 0
    res = pd.read_csv(report)
    assert set(res["split"]) == {"walk_forward", "random"}
    assert set(res["horizon"]) == {1, 2, 3, 7}


def test_newey_west_matches_iid_t_without_lags():
    from tweet_signal.evaluate import newey_west_t

    x = np.random.default_rng(1).normal(0.1, 1, 500)
    iid_t = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert newey_west_t(x, lags=0) == pytest.approx(iid_t)
    # positively autocorrelated series: the HAC t-stat must be smaller than the naive one
    y = np.convolve(np.random.default_rng(2).normal(0.1, 1, 520), np.ones(20) / 20, "valid")
    assert abs(newey_west_t(y, lags=20)) < abs(y.mean() / (y.std() / np.sqrt(len(y))))


def test_feature_groups():
    from tweet_signal.features import MARKET_FEATURES, feature_columns

    panel = pd.DataFrame(columns=[*MARKET_FEATURES, "log_tweets"])
    assert feature_columns(panel, group="market") == list(MARKET_FEATURES)
    with pytest.raises(ValueError):
        feature_columns(panel, group="tweets")
    with pytest.raises(ValueError):
        feature_columns(panel, group="vibes")


def test_report_writes_figure(release_file, tmp_path):
    report = tmp_path / "out" / "r.csv"
    assert main(["report", "--data-dir", str(release_file.parent), "--out", str(report)]) == 0
    assert (tmp_path / "out" / "r_edges.png").exists()
