# `components/alternative-data/`: Alternative data

Non-price data sources for discretionary context: news, social sentiment,
on-chain activity and the economic calendar. `AlternativeDataTab` (default
export) is the root, mounted by `App.tsx` as the **Alt Data** tab.

## Components

| Component | Role |
| :--- | :--- |
| `AlternativeDataTab` | Sub-tab switcher (News, Sentiment, On-Chain, Calendar) plus a data-quality KPI header. |
| `NewsFeed` | News items with a sentiment filter. |
| `SocialSentiment` | Aggregate sentiment gauge and recent social mentions. |
| `EconomicCalendar` | Upcoming macro events with impact levels. |

## Data sources

All content is static mock data defined in the components (`MOCK_NEWS`,
`MOCK_MENTIONS`, `MOCK_EVENTS`, hard-coded KPIs and sentiment score). No Tauri
commands or events are used. The On-Chain sub-tab is a "coming soon"
placeholder.

Wiring real feeds belongs to the backend: per the polyglot rules in
`AGENTS.md`, data ingestion runs in Rust or Go and this folder should only
consume it through `#[tauri::command]`s or events.
