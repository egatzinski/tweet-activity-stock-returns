"""Command-line interface: ``python -m tweet_signal <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tweet_signal.data import CITATION, download
from tweet_signal.features import stock_day_panel
from tweet_signal.labels import HORIZONS
from tweet_signal.pipeline import full_report, load_tweets, run_experiment


def _panel(args: argparse.Namespace) -> pd.DataFrame:
    tweets = load_tweets(args.data_dir, with_pos=args.pos)
    panel = stock_day_panel(tweets, min_tweets=args.min_tweets)
    print(
        f"{len(tweets):,} tweets -> {len(panel):,} stock-days "
        f"({panel['stock'].nunique()} stocks, {panel['date'].nunique()} dates, "
        f">= {args.min_tweets} tweets each); dropped records: {tweets.attrs.get('dropped', 0)}"
    )
    return panel


def cmd_download(args: argparse.Namespace) -> int:
    """Fetch the dataset."""
    print(f"saved to {download(args.data_dir, refresh=args.refresh)}\n{CITATION}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """One horizon/target/split."""
    res = run_experiment(
        _panel(args),
        args.horizon,
        args.target,
        args.split,
        args.pos,
        seed=args.seed,
        group=args.features,
    )
    print(res.round(3).to_string(index=False))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """All experiments, written to ``outputs/``."""
    res = full_report(_panel(args), use_pos=args.pos, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    from tweet_signal.plots import plot_edges

    fig_path = out.with_name(out.stem + "_edges.png")
    plot_edges(res).savefig(fig_path, dpi=110)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"\nwritten to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    p = argparse.ArgumentParser(
        prog="python -m tweet_signal",
        description="Does tweet activity predict short-horizon stock returns?",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data-dir", default="data")
        sp.add_argument("--min-tweets", type=int, default=3)
        sp.add_argument("--pos", action="store_true", help="add spaCy part-of-speech features")
        sp.add_argument("--seed", type=int, default=0)

    sp = sub.add_parser("download", help="download the dataset from Zenodo")
    sp.add_argument("--data-dir", default="data")
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("run", help="one experiment")
    common(sp)
    sp.add_argument("--horizon", type=int, choices=HORIZONS, default=1)
    sp.add_argument("--target", choices=["raw", "excess"], default="raw")
    sp.add_argument("--split", choices=["walk_forward", "random"], default="walk_forward")
    sp.add_argument("--features", choices=["all", "tweets", "market"], default="all")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("report", help="all horizons x targets, plus random-split comparison")
    common(sp)
    sp.add_argument("--out", default="outputs/results.csv")
    sp.set_defaults(func=cmd_report)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
