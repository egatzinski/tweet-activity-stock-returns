from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import HEADER, release_text
from tweet_signal.data import parse_release, read_release, rejoin_records
from tweet_signal.features import BASE_FEATURES, feature_columns, stock_day_panel, tweet_features
from tweet_signal.labels import add_target


def test_rejoin_records_merges_continuation_lines():
    text = (
        f"{HEADER}\n0,first part\nsecond part,Apple,01/02/2017,1,2\n1,whole,Nike,02/02/2017,1,2\n"
    )
    recs = rejoin_records(text)
    assert len(recs) == 3
    assert recs[1] == "0,first part second part,Apple,01/02/2017,1,2"


def test_parse_release_recovers_split_rows_and_uses_day_first_dates():
    df = parse_release(release_text(n_dates=5))
    assert len(df) == 5 * 4 * 3 and df.attrs["dropped"] == 0
    assert df["date"].min() == pd.Timestamp("2017-01-01")
    one = parse_release(f"{HEADER}\n0,t,Apple,04/09/2018,1,0.01,0.01,0.01,0.01,1,1,1,1,0,@a\n")
    assert one.loc[0, "date"] == pd.Timestamp("2018-09-04")  # 4 September, not 9 April


def test_parse_release_drops_malformed_rows():
    text = (
        f"{HEADER}\n0,t,Apple,99/99/2018,1,0.01,0.01,0.01,0.01,1,1,1,1,0,@a\n"
        "1,t,Apple,01/01/2018,1,0.01,0.01,0.01,0.01,1,1,1,1,0,@a\n"
    )
    df = parse_release(text)
    assert len(df) == 1 and df.attrs["dropped"] == 1


def test_read_release_from_file(release_file):
    assert len(read_release(release_file)) == 40 * 4 * 3


def test_read_release_decodes_emoji_and_accents(tmp_path):
    path = tmp_path / "r.csv"
    tweet = "Nestlé \U0001f680"
    row = f"0,{tweet},Nestle,31/01/2017,100,0.01,0.01,0.01,0.01,1e6,12,15,1,0.3,@x"
    path.write_text(f"{HEADER}\n{row}\n", encoding="utf-8")
    df = tweet_features(read_release(path))
    assert df["tweet"].tolist() == [tweet]
    assert df["n_chars"].tolist() == [len(tweet)]


def test_tweet_features():
    t = tweet_features(
        pd.DataFrame({"tweet": ["RT @a hello world https://x.co #win #now", "plain"]})
    )
    assert t["n_words"].tolist() == [5, 1]  # RT, hello, world, #win, #now
    assert t["is_retweet"].tolist() == [1.0, 0.0]
    assert t["n_hashtags"].tolist() == [2, 0]


def test_stock_day_panel_aggregates_and_is_point_in_time():
    tweets = parse_release(release_text(n_dates=10))
    panel = stock_day_panel(tweets, min_tweets=3)
    assert len(panel) == 10 * 4
    assert (panel["n_tweets"] == 3).all()
    assert set(BASE_FEATURES) <= set(panel.columns)
    first = panel.groupby("stock").head(1)
    assert (first["tweet_surprise"] == 0).all()  # no history yet
    # Doubling tweets on the last date must not change earlier surprise values.
    last = tweets["date"].max()
    more = pd.concat([tweets, tweets[tweets["date"] == last]], ignore_index=True)
    panel2 = stock_day_panel(more, min_tweets=3)
    early = panel["date"] < last
    pd.testing.assert_series_equal(
        panel.loc[early, "tweet_surprise"].reset_index(drop=True),
        panel2.loc[panel2["date"] < last, "tweet_surprise"].reset_index(drop=True),
    )
    assert stock_day_panel(tweets, min_tweets=4).empty


def test_feature_columns_requires_pos_when_asked():
    panel = stock_day_panel(parse_release(release_text(n_dates=3)))
    assert feature_columns(panel) == list(BASE_FEATURES)
    with pytest.raises(ValueError, match="missing"):
        feature_columns(panel, use_pos=True)


def test_targets():
    panel = pd.DataFrame(
        {
            "stock": ["A", "B", "C", "A"],
            "date": pd.to_datetime(["2017-01-02"] * 3 + ["2017-01-03"]),
            "ret_1d": [0.02, -0.01, 0.0, 0.01],
        }
    )
    raw = add_target(panel, 1, "raw")
    assert raw["label"].tolist() == [1, 0, 1]  # zero return (C) dropped
    exc = add_target(panel, 1, "excess")
    assert len(exc) == 2  # 2017-01-03 has a single stock -> no cross-section
    assert np.isclose(exc["fwd_ret"].sum(), 0.0)
    assert exc["label"].tolist() == [1, 0]
    with pytest.raises(ValueError):
        add_target(panel, 5)
