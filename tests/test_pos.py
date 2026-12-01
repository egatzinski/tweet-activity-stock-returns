from __future__ import annotations

import pytest

spacy = pytest.importorskip("spacy")
try:
    spacy.load("en_core_web_sm")
except OSError:
    pytest.skip("spaCy model en_core_web_sm not installed", allow_module_level=True)

from tweet_signal.features import POS_FEATURES, pos_shares  # noqa: E402


def test_pos_shares():
    df = pos_shares(["Apple shares jump after strong sales", ""])
    assert list(df.columns) == list(POS_FEATURES)
    assert df.iloc[0].sum() <= 1.0 + 1e-9 and df.iloc[0]["pos_noun_share"] > 0
    assert (df.iloc[1] == 0).all()
