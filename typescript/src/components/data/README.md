# `components/data/`: Data catalog prototypes

Early prototypes for browsing downloadable market datasets and choosing a
data source exchange.

## Components

| Component | Role |
| :--- | :--- |
| `DataCatalog` | Searchable list of historical datasets (OHLCV, trades, order book) with a simulated download button. |
| `ExchangeSelector` | Grid of data source exchanges (`ExchangeId`: polymarket, binance, kraken, deribit) with connection status badges. Controlled via `selected` / `onSelect`. |

## Data sources

None: the dataset list and the exchange statuses are hard-coded, and
"download" only flips the row status after a 2 s timer.

## Notes

- Neither component is mounted by any view. The dataset management UI in
  use is `../data-manager/` (whose `DataCatalog` has the same name but lists
  real local CSV files), and exchange selection in the terminal goes through
  `hooks/useExchange`.
