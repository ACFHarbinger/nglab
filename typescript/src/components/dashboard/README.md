# `components/dashboard/`: Landing dashboard

Widgets for the landing page. `DashboardOverview` is the root, mounted by
`App.tsx` as the **Dashboard** tab. `OrderBook` is also rendered by `App.tsx`
on the Simulation tab.

## Components

| Component | Role | Data source |
| :--- | :--- | :--- |
| `DashboardOverview` | Grid layout combining the widgets below; navigation callbacks go back to `App`. | Props from `App` (`livePrices`, favorites, `riskMetrics`) |
| `UserProfileWidget` | Profile card with a Lightweight Charts P&L area chart. | Generated P&L series; avatar image from `api.dicebear.com` |
| `RiskDashboardWidget` | Risk score, drawdown and VaR gauges. Shown only when risk metrics exist. | `risk_score`, `current_drawdown`, `current_var` of the latest `arena-update` (via `App`) |
| `MarketStatsWidget` | 24 h volume, active traders and peak hours with sparklines. | Static values; `useStreamingGuard` only drives the LIVE/GATED badge |
| `FavoriteMarketsWidget` | Compact cards for favorite markets. | `favorites` and `livePrices` props |
| `TrendingMarketsWidget` | Most active Polymarket markets with probability bars and sparklines. | `get_public_polymarket_markets`; sparklines are generated |
| `GlobalActivityWidget` | Trade activity feed and OSINT/social intelligence tabs. | Static lists; `useStreamingGuard` drives the badge |
| `OrderBook` | Split bid/ask depth view of the arena order book. | `ArenaUpdate.orderbook` (Simulation tab) |
| `HealthDashboard` | Component health and system info, polled on an interval. | `health_check`, `get_system_info` |

## Notes

- `HealthDashboard` is not mounted by any view yet.
- Several widgets show static or generated figures (see the table); only the
  favorites, trending markets, live prices and arena risk metrics are real.
