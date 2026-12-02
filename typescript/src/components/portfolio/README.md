# `components/portfolio/`: Portfolio management

Positions, trade history and allocation analysis. `PortfolioTab` (default
export) is mounted by `App.tsx` as the **Portfolio** tab;
`PortfolioAllocation` is also rendered on its own by
`terminal/TerminalLayout` as the terminal's **Portfolio** tab.

## Components

| Component | Role |
| :--- | :--- |
| `PortfolioTab` | Switches between Positions (open positions with P&L), Allocation (`PortfolioAllocation`) and History (past trades). |
| `PortfolioAllocation` | Allocation pie chart and an efficient-frontier risk/return scatter (Highcharts) with the current portfolio marked. |

## Data sources

No backend calls: the positions, trade history, allocation weights and
frontier points are mock data generated inside the components.

Real portfolio state already exists in the backend: the arena position and
P&L arrive through `useArena` (`arena-update`), and the paper account through
`usePaperTrading`. Optimization results would come from a Rust command (or an
offline Python export) rather than being computed in the UI.
