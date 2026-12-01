"""Download and parse the tweet/stock-return dataset.

Source: K. Sowinska and P. Madhyastha, "A Tweet-based Dataset for Company-Level Stock Return
Prediction" (2020), arXiv:2006.09723. Data: Zenodo, doi:10.5281/zenodo.4662780, CC BY 4.0.
The file is downloaded on demand and never committed.

The release CSV contains tweets with unescaped line breaks, so a naive ``pandas.read_csv``
splits most records across several rows and silently misaligns the columns. :func:`read_release`
re-joins continuation lines before parsing.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

URL = "https://zenodo.org/api/records/4662780/files/reduced_dataset-release.csv/content"
FILENAME = "reduced_dataset-release.csv"
CITATION = (
    "Sowinska, K. & Madhyastha, P. (2020). A Tweet-based Dataset for Company-Level Stock "
    "Return Prediction. arXiv:2006.09723. Data: doi:10.5281/zenodo.4662780 (CC BY 4.0)."
)

COLUMNS = {
    "TWEET": "tweet",
    "STOCK": "stock",
    "DATE": "date",
    "LAST_PRICE": "last_price",
    "1_DAY_RETURN": "ret_1d",
    "2_DAY_RETURN": "ret_2d",
    "3_DAY_RETURN": "ret_3d",
    "7_DAY_RETURN": "ret_7d",
    "PX_VOLUME": "volume",
    "VOLATILITY_10D": "vol_10d",
    "VOLATILITY_30D": "vol_30d",
    "LSTM_POLARITY": "lstm_polarity",
    "TEXTBLOB_POLARITY": "textblob_polarity",
    "MENTION": "mention",
}
NUMERIC = [
    "last_price", "ret_1d", "ret_2d", "ret_3d", "ret_7d",
    "volume", "vol_10d", "vol_30d", "lstm_polarity", "textblob_polarity",
]  # fmt: skip

_RECORD_START = re.compile(r"^\d+,")


def download(cache_dir: str | Path = "data", refresh: bool = False) -> Path:
    """Download the release CSV (about 23 MB) into ``cache_dir`` and return its path."""
    path = Path(cache_dir) / FILENAME
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", URL)
    req = urllib.request.Request(URL, headers={"User-Agent": "tweet-signal/1.0 (research code)"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # fixed https URL
        path.write_bytes(resp.read())
    return path


def rejoin_records(text: str) -> list[str]:
    """Re-join records that were split by line breaks inside tweets.

    Every record starts with its integer row id followed by a comma; any other line is a
    continuation of the previous record.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    records: list[str] = [lines[0]]
    for line in lines[1:]:
        if not line:
            continue
        if _RECORD_START.match(line) or len(records) == 1:
            records.append(line)
        else:
            records[-1] += " " + line
    return records


def parse_release(text: str) -> pd.DataFrame:
    """Parse the release CSV text into a typed DataFrame (one row per tweet).

    Dates are day-first (``31/01/2017``). Rows that still have the wrong number of fields
    or an unparseable date or return are dropped and counted in ``df.attrs["dropped"]``.
    """
    records = rejoin_records(text)
    rows = list(csv.reader(io.StringIO("\n".join(records))))
    header, body = rows[0], rows[1:]
    good = [r for r in body if len(r) == len(header)]
    df = pd.DataFrame(good, columns=header).rename(columns=COLUMNS)
    df = df[list(COLUMNS.values())]
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = df["date"].notna() & df["ret_1d"].notna() & df["stock"].ne("")
    out = df[valid].reset_index(drop=True)
    out.attrs["dropped"] = (len(body) - len(good)) + int((~valid).sum())
    return out


def read_release(path: str | Path) -> pd.DataFrame:
    """Read and parse a downloaded release file."""
    text = Path(path).read_text(encoding="latin-1")
    df = parse_release(text)
    log.info("parsed %d tweets, dropped %d malformed records", len(df), df.attrs["dropped"])
    return df
