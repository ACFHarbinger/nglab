# `components/charts/`: Reusable chart pieces

Presentational chart building blocks shared by other feature folders. None
of them call Tauri commands; they render the data passed in as props.
Every component here has JSDoc (with `@example`) in its source file.

## Components

| Component | Role | Used by |
| :--- | :--- | :--- |
| `PriceChart` | Lightweight Charts line chart of simulated mid-price and portfolio value against the simulation step. | `App.tsx` (Simulation tab, fed by `useArena().history`) |
| `DepthChart` | Dependency-free SVG cumulative depth chart (bids vs asks). | `terminal/OrderBookWidget` |
| `ChartToolbar` | Controlled dropdowns for chart style (`ChartType`) and timeframe (`Timeframe`). | `terminal/TerminalLayout` |
| `IndicatorOverlay` | Menu to add and remove indicators; exports `IndicatorConfig` and `IndicatorType`. | `terminal/TerminalLayout` |

## Data sources

- `PriceChart` takes `ArenaUpdate[]` (the `arena-update` event payload, see
  `hooks/useArena.ts`).
- `DepthChart` takes `{ price, total_quantity }[]` levels, which matches the
  arena `PriceLevel` shape.
- Indicator math lives in `src/utils/indicators.ts`; the overlays are drawn
  by `terminal/TerminalChart`, not by this folder.

## Notes

- `ChartToolbar` and `IndicatorOverlay` are absolutely positioned; render
  them inside a `relative` container together with the chart.
- `DepthChart.maxVolume` and `IndicatorOverlay.onUpdateIndicator` are
  declared but not used yet (documented on the props).
