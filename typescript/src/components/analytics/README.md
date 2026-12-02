# `components/analytics/`: Performance analytics

Performance and risk metrics for the running arena simulation, plus a
cross-exchange arbitrage scanner. `AnalyticsDashboard` is rendered by
`terminal/TerminalLayout` as the terminal's **Analytics** tab.

## Components

| Component | Role |
| :--- | :--- |
| `AnalyticsDashboard` | Metric cards (net P&L, Sharpe ratio, current and max drawdown, volatility, total equity, cash balance, position value and size) and the arbitrage widget. Takes one `info` prop. |
| `ArbitrageWidget` | Compares the best bid/ask of one symbol (default `BTC`) across all configured exchanges and flags crossed markets. Polls every 30 s. |

## Data sources

- `AnalyticsDashboard.info` is built by `TerminalLayout` from the latest
  `arena-update` payload (`useArena`). `ArenaUpdate` has no cash or Sharpe
  fields, so the terminal derives cash and passes Sharpe as `0`.
- `ArbitrageWidget` calls the `get_all_exchange_prices` Tauri command
  (`typescript/src-tauri/src/commands/exchanges.rs`) with `{ symbol }`.
  The command must be registered in `tauri::generate_handler!` for the
  widget to receive data.
