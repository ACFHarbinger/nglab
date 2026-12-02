# `components/scenarios/`: Scenario analysis and stress testing

UI for what-if analysis: price shocks and volatility spikes, Monte Carlo
results, and the market impact of simulated agents.

## Components

| Component | Role |
| :--- | :--- |
| `ScenarioBuilder` | Pick an asset, set shock magnitude and volatility spike, and trigger a "Shock" or "Crash" scenario. |
| `ScenarioDashboard` | Monte Carlo summary (mean price, standard deviation, VaR 95, CVaR 95) and simulated paths. Props: `result`, `isRunning`. |
| `ImpactHeatmap` | Activity, P&L and market impact per simulated agent. |

## Data sources

None yet. `ScenarioBuilder` only logs the requested scenario (its handler has
a TODO for the backend call), `ScenarioDashboard` renders whatever `result` it
is given, and `ImpactHeatmap` uses a hard-coded agent list. No view mounts
these components at the moment.

The computation already exists in Rust (`rust/src/simulation/scenarios.rs`:
`ScenarioEngine`, `MonteCarlo`, `MonteCarloResult`). `ScenarioDashboard`'s
`result` carries the same quantities as `MonteCarloResult` under camelCase
names (`final_price_mean` is `meanPrice`, `final_price_std` is `stdDev`,
`var_95` is `var95`, `cvar_95` is `cvar95`), so wiring it means exposing the
engine through a `#[tauri::command]` and mapping those field names.
