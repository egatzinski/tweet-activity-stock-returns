# tweet-activity-stock-returns

[![CI](https://github.com/egatzinski/tweet-activity-stock-returns/actions/workflows/ci.yml/badge.svg)](https://github.com/egatzinski/tweet-activity-stock-returns/actions/workflows/ci.yml)

**Question:** can the volume, wording and sentiment of tweets about a company predict whether
its stock goes up over the next 1, 2, 3 or 7 days?

**Answer on this dataset: no.** Evaluated walk-forward against a majority-class baseline,
tweet-based features add at most about 2 percentage points of accuracy, with no consistent
pattern across horizons, models or targets. That is within what noise and multiple testing
produce. The single result that looks strong turns out to come from the stock's own
volatility, not from tweets, and it does not survive a change of model.

## Data

85,176 tweets about 100 companies, 31 Jan 2017 to 31 Oct 2018, with the stock's forward 1/2/3/7-day
returns, trailing 10/30-day volatility and two sentiment scores (an LSTM classifier and
TextBlob). The data are from:

> Sowinska, K. & Madhyastha, P. (2020). *A Tweet-based Dataset for Company-Level Stock Return
> Prediction.* [arXiv:2006.09723](https://arxiv.org/abs/2006.09723).
> Data: [doi:10.5281/zenodo.4662780](https://doi.org/10.5281/zenodo.4662780), CC BY 4.0.

`python -m tweet_signal download` fetches the 23 MB release file. The data are not stored in
this repository.

The release CSV contains tweets with raw line breaks, so `pandas.read_csv` splits most records
across several rows and misaligns the columns. `tweet_signal.data` re-joins the broken lines
and recovers **all 85,176 tweets, with 0 unparseable records.** Dates are day-first
(`04/09/2018` is 4 September).

## Method

1. **Unit of analysis: the stock-day.** All tweets about one company on one date are
   aggregated: log tweet count, *tweet surprise* (today's count against the stock's average on
   **earlier** dates only), words and characters per tweet, retweet and hashtag rates, the share
   of positive LSTM labels, mean and positive-share TextBlob polarity, and optionally spaCy
   part-of-speech shares. Stock-days with fewer than 3 tweets are dropped, leaving **3,171
   stock-days (95 stocks, 115 dates).**
2. **Targets.**
   - *raw*: is the stock's forward return positive?
   - *excess*: does it beat the average of the other stocks tweeted about on the same date?
     This removes the common market move, which is what a long/short strategy cares about.
   - Days with an exact-zero return (weekend tweets) are dropped.
3. **Walk-forward evaluation.**
   - The 115 dates are cut into 6 consecutive blocks.
   - Each of the last 5 blocks is predicted by models trained only on earlier dates, with
     training dates in the `horizon + 7` days before the test block purged so that return
     windows cannot overlap.
   - Models: L2-regularised logistic regression and a shallow random forest.
4. **Honest yardsticks.**
   - **Baseline:** predict the most common label of each training fold. A model has to beat
     this to be interesting.
   - **Long/short return:** buy predicted-up and short predicted-down names, equally weighted
     within each date.
   - **Significance:** the long/short t-statistic is computed on calendar-week averages with
     Newey-West errors. Stocks on the same date share news, and multi-day returns of nearby
     dates overlap, so treating rows as independent overstates significance.
5. **Ablation.** Every model is run on three feature sets:
   - **tweet features only**;
   - the stock's trailing **volatility only** (no tweet information);
   - **all** features.

## Results

`python -m tweet_signal report`, logistic regression, walk-forward. "Edge" is out-of-sample
accuracy minus the majority-class baseline, in percentage points (pp). *t* is the Newey-West
t-statistic of the long/short return. 1,746–2,379 test stock-days and 18–20 test weeks per row.

| target | horizon | tweets only: edge (pp) | t | volatility only: edge (pp) | t | all: edge (pp) | t |
|---|---|---|---|---|---|---|---|
| raw | 1d | +0.7 | 0.76 | +0.5 | 0.95 | +0.1 | 1.85 |
| raw | 2d | +1.3 | 0.47 | −1.0 | −1.68 | +1.7 | 1.79 |
| raw | 3d | +2.0 | 1.28 | +1.8 | −0.36 | +3.1 | 1.98 |
| raw | 7d | +0.7 | 1.17 | **+6.0** | 3.21 | +4.4 | 3.32 |
| excess | 1d | +0.5 | −0.34 | +1.3 | 1.21 | −0.5 | 1.04 |
| excess | 2d | +1.2 | 1.29 | +1.3 | 0.49 | +0.6 | 1.14 |
| excess | 3d | +0.7 | 1.31 | +1.5 | 1.41 | +2.3 | 2.32 |
| excess | 7d | −0.5 | 1.63 | +1.3 | 1.86 | +0.8 | 2.51 |

![walk-forward edges](docs/figures/walk_forward_edges.png)

*Error bars are 95% Wilson intervals treating stock-days as independent. They are too narrow
for the same reason given in the method, so use the t-statistics above to judge significance.*

How to read the table:

- **Tweet features alone never beat the baseline by more than 2 pp.**
  - None of the 8 logistic-regression configurations has |t| > 2.
  - The random forest is no better: its tweet-only raw-return edges are −0.2, +1.2, +1.0
    and +0.9 pp.
  - Adding spaCy part-of-speech shares (`--pos`) does not help: the tweet-only raw-return
    edges become −0.6, +1.0, +1.2 and −0.1 pp.
- **The one large number is not about tweets.**
  - The 7-day raw-return result (+6.0 pp, t = 3.2) uses only the stock's trailing
    volatility.
  - The random forest on the same two features gets −1.4 pp.
  - Over a 21-month sample with 18 test weeks, a volatility-regime effect on market
    direction is the likely explanation; it is not a tweet signal. It also disappears for
    excess returns (+1.3 pp).
- **Look-ahead from shuffled cross-validation.** The same models evaluated with shuffled
  5-fold CV look better: the all-features, 1-day edge is +2.2 pp shuffled against +0.1
  walk-forward. Random splits let the model train on other stocks from the *same day* it is
  tested on, and on overlapping multi-day returns.

The report runs 56 related configurations (48 walk-forward and 8 shuffled) on one 21-month
sample, so a handful of |t| ≈ 2 results is about what chance alone produces.

## Quick start

```bash
pip install -r requirements-dev.txt && pip install -e .
python -m tweet_signal download                    # 23 MB from Zenodo into data/
python -m tweet_signal run --horizon 7 --target excess --features tweets
python -m tweet_signal report                      # everything above -> outputs/results.csv + figure
pytest                                             # offline: synthetic data, no download needed

# optional part-of-speech features
pip install -r requirements-nlp.txt
python -m tweet_signal report --pos --out outputs/results_pos.csv
```

`notebooks/analysis.ipynb` walks through the same analysis using the package.

## Layout

```
src/tweet_signal/
  data.py       Zenodo download; repairs line-broken records; day-first dates
  features.py   per-tweet text stats, optional spaCy POS shares, stock-day panel
  labels.py     raw and cross-sectional excess return targets
  evaluate.py   walk-forward splits with purging, baselines, Wilson CI, Newey-West t-stats
  pipeline.py   experiments and the full report
  plots.py      edge-vs-baseline figure
  cli.py        python -m tweet_signal {download, run, report}
tests/          parsing, point-in-time features, targets, splits, statistics, CLI
```

## What changed from the 2022 version

The first version of this project, from 2022, used three notebooks. Rebuilding it fixed
several problems that changed the conclusions:

- **Parsing.**
  - Most records were misaligned by the CSV line breaks, and only 13,934 tweets on 6 stocks
    were used. Now all 85,176 tweets on 100 stocks are recovered.
  - Day-first dates were parsed month-first, which mis-sorted 36 of the 113 dates and
    corrupted the "next day" labels.
- **Evaluation.**
  - Shuffled train/test splits on time-series data were replaced by purged walk-forward
    splits.
  - Results are now compared with a majority-class baseline. The old accuracies of 0.53–0.56
    were at or near the 0.54 a constant prediction would have scored.
- **Target and features.**
  - The label was "price up by the next date with tweets", which could be weeks away; it is
    now the dataset's true 1/2/3/7-day forward return.
  - The closing *price level* is no longer a feature.
- **Data.**
  - The tweet CSVs (38 MB) and an unused second dataset are no longer in the repository.

## Limitations

- Only 21 months of data, with dates clustered around month-ends (115 dates). Few independent
  market episodes are available for testing.
- Sentiment comes from the dataset's precomputed LSTM and TextBlob labels. No finance-specific
  model such as FinBERT was tried.
- No transaction costs. The long/short figures are diagnostics, not a tradable strategy.

## License

Code: MIT ([LICENSE](LICENSE)). The data are CC BY 4.0 from the authors above.
