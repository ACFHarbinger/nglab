# `components/terminal/`: Trading terminal

The trading terminal: a market list, a price chart with indicators, the order
book, the trade tape, algo and market-maker panels and an order entry form.
`TerminalLayout` is the root and is mounted by `App.tsx` as the **Markets**
tab. Every component here has JSDoc (with `@example`) in its source file.

## Components

| Component | Role |
| :--- | :--- |
| `TerminalLayout` | Root layout. Owns market selection, chart type, timeframe and indicator state, and hosts the center tabs (Trading, Analytics, Strategy, Backtest, Portfolio, Training Pipeline, Paper Trading, Settings). |
| `MarketSidebar` | Searchable, filterable market list with exchange selector and favorite toggles. |
| `TerminalChart` | Lightweight Charts area/candlestick chart with SMA, EMA, Bollinger and RSI overlays. Also used by `backtest/`. |
| `OrderBookWidget` | Top 15 levels per side as a list or a cumulative depth chart, with an imbalance bar. |
| `ImbalanceIndicator` | Bid/ask volume split bar used by `OrderBookWidget`. |
| `RecentTradesWidget` | Trade tape, newest first. |
| `TradingFormWidget` | Order entry (limit, FOK, IOC, bracket, pegged, algo) and multi-leg combo orders. |
| `AlgoOrderWidget` | Progress of running TWAP/VWAP/POV/IS orders. |
| `MarketMakerWidget` | Start/stop and configure the simulated market maker. |
| `PaperTradingDashboard` | Paper account view (equity, cash, positions, resting orders). |

Shared pieces come from `../charts/` (`ChartToolbar`, `IndicatorOverlay`,
`DepthChart`), `../trading/ComboBuilder` and the tab views in `../analytics/`,
`../strategy/`, `../backtest/`, `../portfolio/`, `../training/`,
`../settings/` and `../notifications/`.

## Data sources

| Source | Used for |
| :--- | :--- |
| Props from `App` (`usePolymarket`, `useFavorites`) | `livePrices`, `activeMarket`, `startStream`/`stopStream`, favorites. |
| `get_trending_markets` (once on mount) | Extra sidebar markets, merged with built-in demo markets and favorites. |
| `useExchange` / `useMarket` (in `MarketSidebar`) | `list_exchanges`, `get_active_exchange`, `set_active_exchange`, `search_exchange_markets`. |
| `useArena` (`arena-update` event) | Algo order progress, market maker status, Analytics tab metrics. |
| `usePaperTrading` (`paper-update` event) | Paper mode badge, paper dashboard; `get_paper_account`, `toggle_paper_mode`, `reset_paper_account`, `is_paper_mode_active`. |
| `TradingFormWidget` | `submit_limit_order`, `submit_fok_order`, `submit_ioc_order`, `submit_bracket_order`, `submit_pegged_order`, `submit_algo_order`, `submit_spread_order`. |
| `MarketMakerWidget` | `start_market_maker`, `stop_market_maker`. |
| Client-side generators in `TerminalLayout` | Chart history, order book and trade tape (mock data). |

## Current limitations

- Chart history, depth and trades are generated mock data around the
  selected market's price; only the price itself can be live.
- The `Market` order type has no command mapping in `TradingFormWidget`, and
  the wallet balance, position size and combo market list are placeholders.
- See the JSDoc of `TerminalChart` and `TerminalLayout` for known issues
  (hook order in `TerminalChart`, newest-first mock history).
