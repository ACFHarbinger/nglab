/**
 * @module components/scenarios/types
 * @description IPC types of the `run_scenario` Tauri command
 * (typescript/src-tauri/src/commands/scenarios.rs). Field names are
 * snake_case to match the Rust serde structs.
 */

/** Scenario to apply: price shock + vol spike, or a market crash. */
export type ScenarioKind = "shock" | "crash";

/** Input of `run_scenario`. Percentages are in percent, not fractions. */
export interface ScenarioParams {
  /** Asset symbol, e.g. "BTC". */
  asset: string;
  /** Scenario to apply. */
  kind: ScenarioKind;
  /** Spot price before the scenario. */
  spot: number;
  /** Annualised volatility before the scenario, in percent. */
  volatility_pct: number;
  /** Position size in units of the asset (negative for a short). */
  position: number;
  /** Price shock in percent (used by `shock`). */
  price_shock_pct?: number;
  /** Absolute volatility increase in percentage points (used by `shock`). */
  vol_spike_pct?: number;
  /** Crash severity, 1.0 = -10% price / +20 vol points (used by `crash`). */
  severity?: number;
  /** Monte Carlo horizon in days (backend default: 10). */
  horizon_days?: number;
  /** Number of Monte Carlo paths (backend default: 2000). */
  num_simulations?: number;
}

/** Greeks of the reference at-the-money call. */
export interface CallGreeks {
  delta: number;
  gamma: number;
  vega: number;
}

/** Market state and position risk at one point of the scenario. */
export interface RiskSnapshot {
  spot: number;
  volatility_pct: number;
  expected_price: number;
  price_std: number;
  /** 95% VaR of the position over the horizon (positive = loss). */
  var_95: number;
  /** 95% CVaR (expected shortfall) of the position (positive = loss). */
  cvar_95: number;
  atm_call: CallGreeks;
}

/** One bucket of the simulated post-scenario price distribution. */
export interface HistogramBin {
  lower: number;
  upper: number;
  count: number;
}

/** Output of `run_scenario`. */
export interface ScenarioResult {
  asset: string;
  kind: ScenarioKind;
  position: number;
  /** Immediate mark-to-market P&L caused by the scenario. */
  pnl_impact: number;
  /** `pnl_impact` relative to the pre-scenario notional, in percent. */
  pnl_impact_pct: number;
  base: RiskSnapshot;
  stressed: RiskSnapshot;
  horizon_days: number;
  num_simulations: number;
  histogram: HistogramBin[];
}
