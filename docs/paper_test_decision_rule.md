# Paper-test decision rule: Direct and Correction model-gap bots

Fixed on 2026-11-10, before the first paper trade. Do not edit after seeing results.

Bots: `kalshi-model-gap` (Direct ML, cushion or breakout) and `kalshi-corr-gap` (Correction ML). Both are paper only.
Live trading stays locked off. Going live is Michael's decision alone.

## What is judged

- Only paper fills in each bot's `trades.csv`. Not the Mar-Oct backtests and not the Oct 26 - Nov 9 days.
- Edge = win % minus price paid, after Kalshi's fee, per contract. Always read win % next to the average price.
- One trade has a standard deviation of about 33c, so the error at n trades is about 33c / sqrt(n).

## Checkpoints

| Bot | Trades per day | Check | Outcome |
|---|---|---|---|
| Direct | about 9 | 300 trades (about 5 weeks, error about 1.9c) | edge under +1.0c: retire. +1.0c or more: keep running |
| Direct | about 9 | 800 trades (about 3 months, error about 1.2c) | +2.4c or more (t of 2): Michael may consider small real size. Under +1.0c: retire. In between: run to 1,300 trades |
| Correction | about 12 | 300 trades (about 3.5 weeks) | edge under +1.0c: retire. Otherwise same 800-trade check as Direct |

At every check the edge must also stay above zero if each fill were 1c worse than the logged ask.

## Guardrails

- No changes to rules, gap, price band, minutes or conditions during the test.
- A condition added later from `signals.csv` counts only on data after the day it was coded.
- No new scans of Mar-Oct to rescue a bot.
- Day one: compare paper fills to the logged asks.
- Fee confirmed on 2026-11-10 from Kalshi's fee schedule effective July 7, 2026: taker fee is 0.07 x p x (1-p) per contract, rounded up. KXBTC15M has no special multiplier.
- Report gap size against outcome with Kendall tau at each check.

Run `python research/ml_replay/paper_check.py <trades.csv> direct|correction` to print the current status.

## Longshot bot (`kalshi-longshot`), added 2026-11-10

Rule: a 15-minute side priced 15c or less, bought when the normal fair value (distance to the strike divided by the
15-minute volatility times the square root of the time left) beats the ask plus the taker fee by 8 points; first
qualifying minute per contract, 1-14 minutes left, 20 contracts, held to settlement. Paper only.

Backtest of the shipped code: Dec-Aug +1.94c per contract (1,497 trades), Sep-Oct +2.46c (184 trades). Both periods
were used to find the rule, so neither is a holdout.

Decision, fixed before the first paper trade and not to be changed afterwards. Judge on paper fills only, by win %
minus average price paid after the fee, with the win % always shown beside the price. Per-trade standard deviation is
about 30c at these prices, so the standard error is roughly 30c/sqrt(n).

- At 300 trades (about 7 weeks at 5-6 trades a day, standard error about 1.7c): edge under +1.0c retires the bot.
- At 800 trades (about 5 months, standard error about 1.1c): +2.0c or more with t at least 2 may be considered for
  small real size, which is Michael's call alone; under +1.0c retires it; in between runs on to 1,300 trades.
- Report the edge at the logged fills and again with each fill 1c worse, since a longshot ask moves easily.
- No changes to the margin, the 15c ceiling, the minutes checked or the side during the test. Any condition added
  from signals.csv counts only on data after the day it was coded.
- No new scans of Dec-Oct to rescue the bot. Live trading stays locked off.

## Band ML bot (`kalshi-bandml`), added 2026-11-11

Rule: hourly range bands (KXBTC, the 14 nearest BRTI 30 minutes before the close, "between" bands only). Buy YES at the
first minute with 24 down to 7 minutes left where BRTI is inside the band and the Correction model's chance minus the YES
ask minus the taker fee is at least 5 points; two-sided quote, spread at most 10c; one position per band; 10 contracts
(Michael's choice), held to settlement. The model is gradient-boosted trees fit once on Dec 2025 - Aug 2026 and frozen
(data/band_ml_correction.json). Paper only.

Backtest of the shipped model (research/hourly_ml/, one trade per band, candle ask, after fee): Mar-Aug (monthly walk-forward)
1,678 trades, 57.7% vs 52.2c, +3.9c, 6 of 6 months; Sep-Oct (frozen fit) 428 trades, 62.4% vs 54.9c, +5.9c, 2 of 2;
Oct 26-31 41 trades, 65.9% vs 55.6c, +8.6c. The 7-24 minute window and the inside-band condition were chosen after looking at
these same results, so the real edge is probably lower and only the paper test is clean.

Decision, fixed before the first paper trade; judge on paper fills only, win % minus average price after the fee, with the
win % always shown beside the price. Per-trade standard deviation is about 47c, so the standard error is roughly 47c/sqrt(n).

- At 300 trades (about 6 weeks at 7 a day, standard error about 2.7c): edge under +1.0c retires the bot.
- At 800 trades (standard error about 1.7c): +2.0c or more with t at least 2 may be considered for small real size, which
  is Michael's call alone; under +1.0c retires it; in between runs on to 1,300 trades.
- Report the edge at the logged fills and again with each fill 1c worse.
- No refit, no change to the model, the 5-point gap, the 7-24 minute window, the inside-band condition or the side during
  the test. A condition added later from signals.csv or skips.csv counts only on data after the day it was coded.
- skips.csv logs looks that cleared the gap but had BRTI outside the band, so that condition can be checked on new data.
- No new scans of Mar-Oct to rescue the bot. Live trading stays locked off.

## 5 PM range bot (`kalshi-fivepm`), added 2026-11-14

Market: Kalshi's daily "BTC price range at 5pm ET" market ($250 bands, listed the day before) and, on Fridays, the weekly one
($500 bands, listed a week before). They sit in the hourly series' 5 PM slot (event KXBTC-yyMONdd17), so the hourly-band bots
traded them by accident until PR #41; those accidental trades (29, 28 won, +$64) are tagged on the dashboard and not counted
anywhere. This bot trades the slot on purpose, on its own count.

Rule: the range bot's YES rule, unchanged. From 30 minutes left, the 14 "between" bands nearest BRTI 30 minutes before the
close; buy YES at 75-89c when the frozen range model is 10+ points above the ask (spread 2c or less) or at 90-99c when it is
2+ points above; walk the book up to model minus the gap; 20 contracts; one position per band; held to settlement. No NO side.

Research (strategy/five_pm_range/, Dec 2025 - Oct 2026, 284 daily + 46 weekly events, full-life 1-minute quotes): Kalshi's
prices on these markets are as good as on the hourly bands (every taker cell loses 1-4c after fees on both sides; a
realized-vol model loses to Kalshi on Brier 9 of 11 months; maker fills at the bid also lose). Replaying the range bot's YES
rule on the last 30 minutes of these events was the only rule positive in both periods: Dec-Aug 60 trades, 95.0% won at
90.3c, +4.1c; Sep-Oct 18 trades, 94.4% at 90.0c, +3.8c. The NO rule (-2.0c) and the 75-89c "model >= ask" account (-4.6c)
lost in Sep-Oct, so they are left out. Expect about 2 trades a week, so the sample grows slowly.

Decision, fixed before the first paper trade; judge on paper fills only, win % minus average price after the fee, with the
win % always shown beside the price:
- Under +1.0c at 300 trades retires it. At or above +2.4c at 800 trades it may be proposed for a small real size, which is
  Michael's call alone. In between it runs on.
- No changes to the gaps, the 75c floor, the window or the side during the test. Live trading stays locked off.

## Lock-in bot (`kalshi-lockin`), added 2026-11-13

Rule: 15-minute BTC market, checked at 50, 40, 30, 20 and 10 seconds before the close. Kalshi settles on the average of the
60 BRTI prints before the close, so inside the last minute part of the result is already locked in. The bot takes the
settlement-aware chance of each side (locked prints plus the shrinking variance of the prints still to come, settlement.py)
and buys the side whose chance beats the ask plus the taker fee by 5 points. First qualifying check per contract, 20
contracts at the ask, held to settlement. A check acted on more than 4 s late, a check with only an exchange proxy price,
and a bought side with a spread over 2c are skipped and logged (signals.csv, skips.csv). Paper only.

Backtest (research notes in strategy/settlement_average_test.xlsx, sheets under60_rule and under60_by_sec_conf; prices are
Kalshi trade prints within 10 s, not live asks): Dec-Aug 498 trades, 80.5% vs 62.8c, +16.5c per contract, 9 of 9 months;
Sep-Oct 160 trades, 76.2% vs 67.8c, +7.2c, 2 of 2 months. The 5-point margin, the 10-second quote age and the seconds grid
were chosen after about 30 looks at this same data, so neither period is a holdout. The shipped code replayed on the
Aug 1 - Oct 25 2026 trade prints (research/lockin/README.md): Aug 124 trades 82.3% vs 68.6c +12.5c; Sep-Oct 317 trades
79.2% vs 71.1c +6.9c (about twice the test's trade count at the same edge).

Decision, fixed before the first paper trade and not to be changed afterwards. Judge on paper fills only, by win % minus
average price paid after the fee, with the win % always shown beside the price. Per-trade standard deviation is about 40c
at these prices, so the standard error is roughly 40c/sqrt(n).

- At 300 trades (about 4 months at 2-3 trades a day, standard error about 2.3c): edge under +1.0c retires the bot.
- At 800 trades (standard error about 1.4c): +2.4c or more with t at least 2 may be considered for small real size, which
  is Michael's call alone; under +1.0c retires it; in between runs on to 1,300 trades.
- Report the edge at the logged fills and again with each fill 1c worse (the lock-in page shows both), and the split by
  seconds left (10/20/30/40/50) and by side.
- Day one: compare the logged lag (seconds between the check second and the decision) with the 4-second limit, and the
  count of late or proxy-price skips. A 10-second-left decision made 3 s late is a different trade than the one tested.
- No changes to the margin, the seconds grid, the 4-second lag limit or the spread skip during the test. A condition added
  later from signals.csv or skips.csv counts only on data after the day it was coded.
- No new scans of Dec-Oct to rescue the bot. Live trading stays locked off.

## Correction Unleashed ML bot (`kalshi-unleashed`), added 2026-11-17

Rule: the Correction ML model of `kalshi-corr-gap` with its limits taken off. At each minute mark from 14 down to 1 minute
left on the 15-minute BTC markets, buy YES or NO at any ask from 1c to 99c when (model chance of winning minus ask minus
taker fee) divided by (ask plus fee) is at least 5%. If both sides qualify, the bigger predicted return. First qualifying
minute per contract is the one look. 20 contracts at the ask (walking the book only while the predicted return stays at
5%), held to settlement. Paper only. Live trading stays locked off, no loss limits. The model is the same frozen Dec-Aug
fit (`data/model_gap_correction.json`), trained on 14 to 1 minutes left, so the bot does not act in the last minute.

Backtest (research/unleashed/, one trade per contract, trade-print asks, after fee, win % vs average price):

| Period | Trades | Win % vs price | After fee |
|---|---|---|---|
| Mar-Aug (monthly out-of-fold model) | 15,808 | 46.4 vs 46.1 | -1.25c |
| Sep-Oct (frozen model, the only period it has not seen) | 4,239 | 46.7 vs 44.7 | +0.66c (standard error 0.68c) |

The model does not beat Kalshi's price on Brier score (x1000, worse by +2.06 Mar-Aug and +1.17 Sep-Oct). Asks of 70c and up were
the only slice positive in both periods (+0.6c, +3.7c). That cut was found after seeing the data and is NOT part of the rule.

Decision, fixed before the first paper trade and not to be changed afterwards. Judge on paper fills only, by win % minus
average price paid after the fee, with the win % always shown beside the price. Per-trade standard deviation is about 45c,
so the standard error is roughly 45c/sqrt(n).

- At 300 trades (about 1 to 2 weeks at 20 to 30 trades a day, standard error about 2.6c): edge under +1.0c retires the bot.
- At 800 trades (standard error about 1.6c): +2.4c or more with t at least 2 may be considered for small real size, which is
  Michael's call alone; under +1.0c retires it; in between runs on to 1,300 trades.
- Report the edge at the logged fills and again with each fill 1c worse, by side, by 10c price bucket and by minutes left.
- No change to the 5% threshold, the 1-99c range, the minutes checked, the sides or the model during the test. A condition
  added later from signals.csv counts only on data after the day it was coded.
- No new scans of Mar-Oct to rescue the bot. Live trading stays locked off.


## Direct pocket ML bot (`kalshi-pocket`), added 2026-11-17

Rule: the Direct ML model (`data/model_gap_direct.json`, BRTI inputs only, frozen Dec-Aug fit). At each minute mark from 14 down
to 4 minutes left on the 15-minute BTC markets, a side is a look when (a) the model's chance of winning is at least 5 points over
that side's ask (before the fee) and (b) BRTI is at least 0.10% past the strike on that side. Either side, any ask from 1c to 99c.
The first look per contract is the one trade: 20 contracts at the ask (walking the book while the gap stays at 5 points), held to
settlement. Paper only. Live trading stays locked off, no loss limits. Every later look is logged without trading, with its look
number and consecutive-minute run length (`look_no`, `run_no`, `dev_pct` in signals.csv), so the third-consecutive-look variant
can be judged on logged asks. Taking the third consecutive look as the trade is a separate decision, made only after the first-look
bot has been judged.

Backtest (research/unleashed/, trade-print asks, after fee, win % vs average price, average / median):

| Period | First look | Third consecutive minute |
|---|---|---|
| Mar-Aug (monthly out-of-fold model) | 2,139 trades, 82% vs 78, +3.0c / +17.0c | 385 trades, 88% vs 82, +5.2c / +14.1c |
| Sep-Oct (frozen model, not seen by the fit) | 710 trades, 85% vs 80, +4.2c / +16.0c | 172 trades, 92% vs 85, +6.9c / +12.2c |

YES and NO are both positive in both periods. The pocket was found by scanning the same data, so neither period is a clean test.
Without the 0.10% condition or without the gap the same model shows about 0c, so both conditions are part of the rule. A fill 1c
worse takes about 1c off every number. Checks at 4 to 1 minutes left were tested and the 1-3 minute trades lose; they are not used.

Decision, fixed before the first paper trade and not to be changed afterwards. Judge on paper fills only, by win % minus average
price paid after the fee, with the win % always shown beside the price. Per-trade standard deviation is about 35c, so the
standard error is roughly 35c/sqrt(n). Expect about 8 to 11 trades a day.

- At 300 trades (about 4 to 5 weeks, standard error about 2c): edge under +1.0c retires the bot.
- At 800 trades (standard error about 1.2c): +2.4c or more with t at least 2 may be considered for small real size, which is
  Michael's call alone; under +1.0c retires it; in between runs on to 1,300 trades.
- Report the edge at the logged fills and again with each fill 1c worse, by side, by 10c price bucket and by minutes left.
- No change to the 5-point gap, the 0.10% deviation, the 14-to-4 minute window, the sides or the model during the test.
- No new scans of Mar-Oct to rescue the bot. Live trading stays locked off.

## Outcomes at the 2026-12-28 review (Michael's call, thread "Review paper bot results")

Paper fills only, 5 PM daily-market fills excluded, edge = win % minus average price after the fee.

| Bot | Trades | Win % vs price | Edge | Outcome |
|---|---|---|---|---|
| Correction ML NO (`kalshi-corr-gap`) | 355 | 77.7 vs 76.2c | +0.25c | under +1.0c at 300: **retired** (service removed in setup.sh) |
| Longshot (`kalshi-longshot`) | 554 | 9.7 vs 8.7c | +0.46c | under +1.0c at 300: **retired** |
| Direct pocket ML (`kalshi-pocket`) | 1,973 | 71.7 vs 72.1c | -1.8c | **retired** |
| Correction Unleashed ML (`kalshi-unleashed`) | 3,566 | 46.5 vs 48.1c | -3.0c | **retired** (expected to fail; built as a check) |
| Direct ML NO (`kalshi-model-gap`) | 480 | 85.4 vs 82.2c | +2.19c (t 1.4) | passed the 300 check; runs on to the 800 check |
| Band ML (`kalshi-bandml`) | 328 | 38.1 vs 34.2c | +2.43c (t 1.0) | passed the 300 check; runs on to the 800 check |

The retired bots' log folders and `paper-logs-*` branches are kept so the dashboard still shows their history.
