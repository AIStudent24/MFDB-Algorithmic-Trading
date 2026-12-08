# MFDB V16 — Monthly Dip-Adjusted Momentum
FIN 7053 | University of Cincinnati | December 2026

A long-only research project combining multi-horizon relative-strength ranking with a continuous pullback weight tilt. Sixteen variants were evaluated on a fixed 81-stock universe; V16 is a retrospective research candidate. This is an educational paper-trading project, not investment advice or validated live performance.

## Results (hypothetical, Jan 2017–Dec 4 2026)
| Strategy | CAGR | Sharpe (3% RF) | Worst signed drawdown | Total modeled costs |
|---|---:|---:|---:|---:|
| V16 | 18.77% | 0.842 | -24.70% | $9,257 |
| V12 | 18.05% | 0.768 | -33.96% | $8,699 |
| SPY | 14.25% | 0.667 | -33.79% | $50 |

Five bps per side; $100k starting NAV; cash earns zero. Historical performance is net of modeled transaction costs, before taxes. V16 missed the no-increase-in-cost/NAV selection rule and had weaker 2022–2023 validation. Repeated testing and fixed-universe survivorship bias mean no independent holdout remains. The historical results are separate from the paper execution evidence below.

## Verified paper-trading demonstration
On December 8, 2026, the bot automatically submitted 20 buy limit orders through Alpaca; all 20 were reported filled by the broker between 9:36:32 and 9:36:38 AM ET. Starting paper equity was $100,000, with $95,308.93 deployed and $4,691.07 remaining in cash. At 1:56 PM ET, paper equity was $100,459.68 (+0.46% intraday). The bot halted at its final open-order reconciliation check; subsequent dashboard verification confirmed the 20 fills, but continuous monitoring has not been verified after that halt. One session does not validate strategy profitability or live execution. Figures are from the author's paper-account screenshots; account identifiers and raw order logs are intentionally omitted.

## Repository structure
- `research/`: notebooks for V1–V16; the original V16 matched-date trade-log bug is fixed for SPY. Early research notebook uses SIP rather than IEX. Earlier notebooks are archived research; V16 is the final comparison. The V16 notebook's original selection screen keeps V12 by default for its optional paper preview; use the separate paper daemon for V16. Keep optional order submission cells disabled during backtests.
- `paper_trading/`: original deterministic engine, fixed universe, synthetic tests, latest paper-only API daemon (with optional after-hours bootstrap).
- `results/`: aggregated metrics only. Daily price data, order logs, account state and API keys are not distributed. Verify data license before public sharing.

## Research reproduction
Open `research/MFDB_Alpaca_V16.ipynb` in VS Code/Jupyter. Install the notebook dependencies and enter Alpaca paper credentials via prompts or local environment variables. SIP historical data and the fixed universe must be available. Run sections 1–10; never enable notebook paper orders during research. Historical adjusted data can change. Reproduce the results before claiming exact replication.

## Paper-only deployment
Use a dedicated flat Alpaca paper account. From `paper_trading/`:
```powershell
py -m pip install -r requirements.txt
py test_v16.py
py v16_bot.py --preview
py v16_bot.py --run --account-id YOUR_ACCOUNT_ID
```
Do not share credentials or run two bots on one account. Use preview before any execution. The optional `--bootstrap-extended` starts a one-time regular/after-hours catch-up, if supported; it is not identical to backtested next-open execution. The normal daemon requires a valid opening window, data checks and cash-limited execution. Paper orders may remain unfilled or be rejected. Keep the computer awake and terminal running. If a run halts, check broker orders and positions before changing locks or state. Never blindly reset execution state. Actual account/API execution must be verified independently. `Ctrl+C` stops future scheduling, not existing broker orders.

## Research limitations and next work
Point-in-time universe, independent forward test, proper walk-forward and multiple-testing correction, measured implementation shortfall and nonlinear impact/capacity estimates. V16 does not use a numerical MVO solver, short selling, leverage, or pairs-trading arbitrage.
