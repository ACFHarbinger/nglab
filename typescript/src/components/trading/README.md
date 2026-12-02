# `components/trading/`: Order construction helpers

Reusable order-building UI shared by the trading terminal.

## Components

| Component | Role |
| :--- | :--- |
| `ComboBuilder` | Builds a multi-leg spread from a market list: add legs (`SpreadLeg`: asset, Buy/Sell, ratio), apply presets (Calendar, Butterfly, Straddle) and see an estimated net price. Reports the legs through `onSpreadChange`. |

`ComboBuilder` is rendered by `terminal/TradingFormWidget` in its **Combo**
mode.

## Data sources

`ComboBuilder` calls no commands; it works on the `markets` prop. The parent
(`TradingFormWidget`) converts the legs and submits them with the
`submit_spread_order` Tauri command, which hands a `SpreadOrder` to the arena
simulation.

## Notes

- The market list passed by `TradingFormWidget`, the spread's limit price and
  its quantity are placeholders, and the presets pick legs by offset into the
  market list rather than by real expiries or strikes.
