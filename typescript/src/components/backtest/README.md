# `components/backtest/`: Backtesting

Configure and run a strategy backtest and review its equity curve and summary
statistics. `BacktestDashboard` is rendered by `terminal/TerminalLayout` as the
terminal's **Backtest** tab.

## Components

| Component | Role |
| :--- | :--- |
| `BacktestDashboard` | Owns the config and result state, runs the backtest and shows stats plus an equity curve (`terminal/TerminalChart`). |
| `BacktestConfigPanel` | Controlled form for `BacktestConfig` (symbol, date range, initial capital) plus a strategy selector, with a Run button. |

## Data sources

No backend calls yet. "Run" waits 1.5 s and generates a random-walk equity
curve from the initial capital; max drawdown and win rate are fixed
placeholder values. The strategy selector is a static list that is not wired to
`BacktestConfig.strategyId`, and `timeframe` has no input.

A real implementation would send `BacktestConfig` to a Rust
`#[tauri::command]` that replays historical data through the simulation
engine and returns the equity series.
