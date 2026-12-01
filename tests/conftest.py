from __future__ import annotations

import numpy as np
import pytest

HEADER = (
    ",TWEET,STOCK,DATE,LAST_PRICE,1_DAY_RETURN,2_DAY_RETURN,3_DAY_RETURN,7_DAY_RETURN,"
    "PX_VOLUME,VOLATILITY_10D,VOLATILITY_30D,LSTM_POLARITY,TEXTBLOB_POLARITY,MENTION"
)


def release_text(
    n_dates: int = 40, stocks=("Apple", "Nike", "eBay", "Amazon"), seed: int = 0
) -> str:
    """A small file in the release format, including tweets broken across lines."""
    rng = np.random.default_rng(seed)
    lines = [HEADER]
    i = 0
    for d in range(n_dates):
        day, month = 1 + d % 28, 1 + (d // 28) % 12
        date = f"{day:02d}/{month:02d}/2017"
        for s in stocks:
            r = rng.normal(0, 0.01, 4)
            for k in range(3):
                pol = rng.choice([-1, 1])
                tweet = f"RT {s} looks great #stock{k}" if pol > 0 else f"{s}\nnot so good today"
                if "\n" in tweet:  # raw newline inside an unquoted tweet, as in the release
                    first, rest = tweet.split("\n")
                    lines.append(f"{i},{first}")
                    lines.append(
                        f"{rest},{s},{date},100.0,{r[0]},{r[1]},{r[2]},{r[3]},1e6,12.0,15.0,{pol},0.1,@x"
                    )
                else:
                    lines.append(
                        f"{i},{tweet},{s},{date},100.0,{r[0]},{r[1]},{r[2]},{r[3]},1e6,12.0,15.0,{pol},0.3,@x"
                    )
                i += 1
    return "\n".join(lines) + "\n"


@pytest.fixture
def release_file(tmp_path):
    path = tmp_path / "data" / "reduced_dataset-release.csv"
    path.parent.mkdir()
    path.write_text(release_text(), encoding="latin-1")
    return path
