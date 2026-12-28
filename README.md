# Kalshi BTC 15-minute strategy

An indicator engine, an exit-method backtester and a paper trader for Kalshi's
15-minute Bitcoin YES/NO markets (series `KXBTC15M`).

**Live trading is off.** There is no live order routing in this version. The
`live` command refuses to run unless `trading.live_trading_enabled = true` is set in the
config **and** `KALSHI_LIVE_TRADING=I_ACCEPT_REAL_MONEY_RISK` is set in the
environment. Even with both set, it stops with "not implemented". Real order routing
will be added and reviewed separately, after paper trading.

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest                                    # 20 tests

# Pipeline test on SYNTHETIC data (its P&L means nothing)
python -m kalshi_btc_bot synth --out data/synthetic --hours 48
python -m kalshi_btc_bot backtest --data data/synthetic --out results/synthetic

# Backtest on real data (format below)
python -m kalshi_btc_bot backtest --data path/to/folder --out results/real

# Paper trading on live Kalshi + BTC data. No orders are sent.
python -m kalshi_btc_bot paper --out runs/paper --minutes 240
```

### Order-book recorder

Kalshi keeps no order-book history, so record it yourself. This runs read-only and writes one
line per second (open contract, top 10 book levels, best YES bid/ask, Coinbase/Kraken/Bitstamp/Binance
BTC prices) to `data/recordings/<UTC date>/<hour>.jsonl.gz`:

```bash
python -m kalshi_btc_bot record --out data/recordings            # runs until stopped
```

Run it on an always-on machine. It uses about 1 request per second to Kalshi's public API.

A paper session also records `btc.csv`, `quotes.csv` and `markets.csv` into
`runs/paper/recorded_data/`. You can backtest that folder later, so a few days of
paper trading builds a real executable-price dataset.

### Late-breakdown NO paper trader

The one rule that held up on data it had never seen (Dec 2025 - Apr 2026). It buys NO when
BRTI first breaks $5 below the hard bottom or the previous 15-minute low with 1-2 minutes
left, the 15m/60m/24h moving averages are not already stacked down,
and NO costs 96c or less. A second, separately logged line paper trades the YES mirror (breaks
above the hard top or previous 15-minute high, YES 58-92c). Paper only: no orders are sent.

```bash
export KALSHI_KEY_ID=...            # read-only key, used for BRTI history
export KALSHI_KEY_FILE=/path/key.pem
python -m kalshi_btc_bot paper-breakdown --out runs/breakdown --stake 20
```

It writes `sessions.csv` (levels per session), `signals.csv` (every break it judged, with the
order book), `trades.csv` (paper fills walked through the real book, Kalshi fees, settlement),
`prices/` (1-second prices) and `status.json`. Prices are the real BRTI from Kalshi's CF
Benchmarks feed (about 1 s behind); if it stalls, the bot falls back to exchange mid prices
corrected to BRTI.

Server install (Ubuntu): `deploy/setup.sh`. It installs a service that restarts on reboot and
pushes the logs to the `paper-logs` branch every hour. `kbot status | log | update`.

### Last-minute lock-in paper trader

Kalshi settles each 15-minute contract on the average of the last 60 BRTI prints, so inside the final minute part
of the result is already known. `paper-lockin` checks at 50, 40, 30, 20 and 10 seconds before the close and buys
the side whose settlement-aware chance (locked prints plus the remaining variance, `settlement.py`) beats the ask
plus the fee by 5 points; one trade per contract, 20 contracts, held to settlement. Paper only. Logs:
`signals.csv` (every check), `skips.csv` (spread skips), `trades.csv`, `open_trades.json`, `status.json`. The
dashboard shows it at `/<token>/lockin/`. Decision rule: `docs/paper_test_decision_rule.md`.

```bash
python -m kalshi_btc_bot paper-lockin --out runs/lockin --contracts 20
```

### Correction Unleashed ML paper trader

**Retired 2026-12-28** (paper: 3,566 trades, 46.5% won at 48.1c, -3.0c per contract after fees). The service is removed by
`deploy/setup.sh`; the code and the `paper-logs-unleashed` branch stay for the record.

`paper-unleashed` runs the Correction ML model of `paper-corr-gap` without its limits: at each minute mark from 14 down to
1 minute left it buys YES or NO at any ask from 1c to 99c when (model chance minus ask minus fee) / (ask plus fee) is at
least 5%; first qualifying minute per contract, 20 contracts, held to settlement. Paper only. Logs: `signals.csv` (every
check), `trades.csv` (with `pred_return_pct`), `open_trades.json`, `status.json`. Shown on the ML models page at
`/<token>/models/`. Backtest and decision rule: `docs/paper_test_decision_rule.md`, scripts in `research/unleashed/`.

```bash
python -m kalshi_btc_bot paper-unleashed --out runs/unleashed --contracts 20
```

### Direct pocket ML paper trader

**Retired 2026-12-28** (paper: 1,973 trades, 71.7% won at 72.1c, -1.8c per contract after fees). Service removed; code and
`paper-logs-pocket` branch kept.

`paper-pocket` runs the Direct ML model (BRTI inputs only) on both sides, any ask from 1c to 99c, at the minute marks from
14 down to 4 minutes left. A side is a look when the model's chance beats its ask by at least 5 points (before the fee) and
BRTI is at least 0.10% past the strike on that side; first look per contract is the one trade, 20 contracts, held to
settlement. Paper only. Later looks are logged with `look_no`, `run_no` and `dev_pct` in `signals.csv` so the
third-consecutive-look variant can be judged. Shown on the ML models page. Backtest and decision rule:
`docs/paper_test_decision_rule.md`, scripts in `research/unleashed/` (`pocket_looks.py`).

```bash
python -m kalshi_btc_bot paper-pocket --out runs/pocket --contracts 20
```

## How the spec maps to the code

| Spec section | Code |
|---|---|
| 2. Asymmetrical Bollinger entry (MA50/250/500, SD250, Z, separate upper/lower breaches) | `indicators.EntryIndicator` |
| 3. Golden cross within 120 s of a lower breach, YES between 0.30 and 0.70, not expired | `EntryIndicator` + `engine.StrategyEngine._check_entry` |
| 4. Exit bands: 20 x 5 s candles, 2 SD | `indicators.ExitBands` |
| 5–6. Trailing stop: activates at BTC >= upper exit band, exits after 60 s continuously below middle (12 x 5 s closes), resets on a close at or above middle, else hold to settlement | `indicators.TrailingStop` |
| 7. Four-way exit comparison on identical entries | `backtest.run_backtest` |
| 8. Quantity, position limits, duplicate-order guard, logging, paper trading | `config.TradingConfig`, `broker.PaperBroker`, `engine.EventLog`, `paper.run_paper` |

The entry model (`EntryIndicator`) and the exit model (`ExitBands` + `TrailingStop`)
are separate classes with separate configs. `IndicatorHub` computes both once per
second and feeds every strategy engine. The backtester and the paper trader run
the same classes, so they produce the same signals on the same data.

### The four exit methods (`config.DEFAULT_EXIT_METHODS`)

| Name | Bands | Confirmation | Needs upper-band activation |
|---|---|---|---|
| `hold_to_settlement` | none | n/a | n/a |
| `orig_250s_mid_30s` | 250 x 1 s (MA250 middle) | 30 s below MA250 | no (configurable) |
| `bb20x5s_60s` | 20 x 5 s | 60 s (12 closes) | yes |
| `bb20x1m_60s` | 20 x 1 min | 60 s (1 close) | yes |

The spec does not say whether the original 250-second exit waited for an upper-band
touch. I read it as a plain middle-band exit. Set `require_activation = true` on that
method to gate it like the others.

## Execution model

* Every order fills against the Kalshi quote **1 second after** the decision (`latency_s`),
  never against the quote the decision used.
* **Executable pricing:** buys walk the YES asks up to a limit of signal price + $0.02 and
  are immediate-or-cancel (partial fills are allowed, and a missed fill is logged). Exits
  sell into the YES bids and keep working until filled or the market closes.
* **Last-trade pricing** fills everything at the last trade, which matches the Oct 26
  exploration. The report shows both.
* Fees use Kalshi's taker formula `ceil(0.07 × C × P × (1−P))` to the cent, on buys and
  early sells. Settlement has no fee. Check the current fee schedule for this series.
* Limits: one entry per contract (`max_entries_per_contract`) and `max_open_positions`
  per engine. Order IDs are unique, so the broker rejects a duplicate submission. With one
  entry per contract, every exit method sees the same entries, and each run verifies this.

## Settlement

Kalshi settles on the CF Benchmarks **BRTI 60-second average**, not on any one
exchange. The backtester uses, in order of preference:

1. the official `result` column in `markets.csv`;
2. otherwise a 60-second average of the `brti` column in `btc.csv`;
3. otherwise a 60-second average of spot. This is only an estimate, and the report says so.

YES if the average is `>=` the strike (`settlement.yes_if`). Confirm this against the
contract terms. Paper trading waits up to an hour for Kalshi's official result before it
falls back to the estimate.

Indicators use spot. Paper trading defaults to the median of Coinbase, Kraken and
Bitstamp, which are BRTI constituents. That is closer to BRTI than one venue, but it is
still not BRTI.

## Data format for backtests

`btc.csv`: one row per second (gaps are forward-filled and counted in the report)

```
timestamp,price,brti        # timestamp: epoch s, epoch ms, or ISO-8601; brti optional
```

`markets.csv`

```
ticker,open_time,close_time,strike,result     # result (yes/no) optional
```

`quotes.csv`: Kalshi YES top of book. Any cadence works; the latest quote within 10 s is used.

```
timestamp,ticker,yes_bid,yes_ask,yes_bid_size,yes_ask_size,last_price   # prices in dollars
```

For a last-trade-only dataset like the Oct 26 one, leave the bid and ask empty, fill
`last_price`, and set `entry.yes_price_field = "last"`. Only the last-trade table will
be meaningful.

## Outputs

* `report.md`: the exit-method comparison table (gross, fees, net) for both pricing modes
* `summary.csv`, `trades.csv`: per method and per trade (entry and exit times, prices, reasons, P&L)
* `events.jsonl`: every signal (with indicator values and the reason for any rejection),
  order, fill, trailing-stop activation, exit and settlement, with time remaining

## Known limits

* The Kalshi and exchange clients (`live_data.py`) follow the public APIs but could not be
  run against the real endpoints from the build environment. Check the first paper
  session's log.
* Paper trading polls REST once per second. Use a WebSocket feed for lower latency.
* Synthetic data (`synth`) only exercises the code. Its P&L tells you nothing.
* The Oct 26 numbers (12 entries) are too few to choose an exit method. Run the comparison
  on weeks of recorded executable-price data first.
