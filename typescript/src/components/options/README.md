# `components/options/`: Options analytics

Options-specific views: an option chain, an implied-volatility surface and a
multi-leg options strategy builder with a payoff diagram.

## Components

| Component | Role |
| :--- | :--- |
| `OptionsChain` | Calls and puts side by side per strike (bid, ask, volume, IV, delta), filterable by expiry. Props: `underlyingPrice`, `calls`, `puts`. |
| `VolatilitySurface` | Heatmap of implied volatility by strike and expiry. Prop: `data` (`{ strike, expiry, iv }` points). |
| `StrategyBuilder` | Add call/put legs (buy/sell, strike, expiry, quantity) and view the at-expiry payoff diagram. |

## Data sources

None: all three components are presentational and no view mounts them yet,
so there is no data flow. `StrategyBuilder`'s payoff ignores option premiums
(intrinsic value only).

Option pricing already exists in the backend (`pricing_black_scholes`,
`pricing_rough_heston`, `pricing_rbergomi`, used by `PricingTab.tsx`); a chain
or surface would be fed from Rust commands built on the same models.

## Notes

- `options/StrategyBuilder` is unrelated to `strategy/StrategyBuilder` (the
  rule-based trading strategy editor).
