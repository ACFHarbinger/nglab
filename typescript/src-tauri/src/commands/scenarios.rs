/*!
 * Scenario stress-testing commands.
 *
 * Exposes the `nglab::simulation::scenarios` engine to the UI: a stress
 * scenario (price shock + volatility spike, or a market crash) is applied to
 * an `OptionsMarket` through `ScenarioEngine`, and Monte Carlo risk (VaR /
 * CVaR) is computed for the position before and after the stress.
 *
 * All percentage inputs (`*_pct`) are converted to the engine's fractional
 * units here, and only aggregates (no raw Monte Carlo paths) are returned
 * over IPC.
 */

use nglab::simulation::options::{OptionContract, OptionType, OptionsMarket};
use nglab::simulation::scenarios::{MonteCarlo, Scenario, ScenarioEngine};
use serde::{Deserialize, Serialize};

/// Fewest Monte Carlo paths accepted (the 95% tail needs enough samples).
const MIN_SIMULATIONS: usize = 100;
/// Most Monte Carlo paths accepted (the engine keeps every path in memory).
const MAX_SIMULATIONS: usize = 5_000;
/// Longest risk horizon accepted, in days.
const MAX_HORIZON_DAYS: usize = 365;
/// Number of buckets in the returned price distribution.
const HISTOGRAM_BINS: usize = 20;
/// Expiry of the reference at-the-money call, in days.
const ATM_CALL_EXPIRY_DAYS: u64 = 30;
/// Risk-free rate used to price the reference option.
const RISK_FREE_RATE: f64 = 0.05;
/// Crypto assets trade every calendar day.
const DAYS_PER_YEAR: f64 = 365.0;

/// Which stress scenario to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioKind {
    /// `Scenario::PriceShock` followed by `Scenario::VolatilitySpike`.
    Shock,
    /// `Scenario::MarketCrash` with the requested severity.
    Crash,
}

/// Input of the `run_scenario` command.
#[derive(Debug, Clone, Deserialize)]
pub struct ScenarioParams {
    /// Asset symbol, e.g. "BTC".
    pub asset: String,
    /// Scenario to apply.
    pub kind: ScenarioKind,
    /// Spot price before the scenario.
    pub spot: f64,
    /// Annualised volatility before the scenario, in percent (60 = 60%).
    pub volatility_pct: f64,
    /// Position size in units of the asset (negative for a short).
    pub position: f64,
    /// Price shock in percent (-20 = -20%). Used by `shock`.
    #[serde(default)]
    pub price_shock_pct: f64,
    /// Absolute volatility increase in percentage points. Used by `shock`.
    #[serde(default)]
    pub vol_spike_pct: f64,
    /// Crash severity (1.0 = -10% price, +20 vol points). Used by `crash`.
    #[serde(default = "default_severity")]
    pub severity: f64,
    /// Monte Carlo risk horizon in days.
    #[serde(default = "default_horizon_days")]
    pub horizon_days: usize,
    /// Number of Monte Carlo paths.
    #[serde(default = "default_num_simulations")]
    pub num_simulations: usize,
}

fn default_severity() -> f64 {
    1.0
}

fn default_horizon_days() -> usize {
    10
}

fn default_num_simulations() -> usize {
    2_000
}

/// Greeks of the reference at-the-money call.
#[derive(Debug, Clone, Serialize)]
pub struct CallGreeks {
    /// Sensitivity to the underlying price.
    pub delta: f64,
    /// Sensitivity of delta to the underlying price.
    pub gamma: f64,
    /// Sensitivity to volatility.
    pub vega: f64,
}

/// Market state and position risk at one point of the scenario.
#[derive(Debug, Clone, Serialize)]
pub struct RiskSnapshot {
    /// Spot price of the asset.
    pub spot: f64,
    /// Annualised volatility, in percent.
    pub volatility_pct: f64,
    /// Mean simulated price at the horizon.
    pub expected_price: f64,
    /// Standard deviation of the simulated price at the horizon.
    pub price_std: f64,
    /// 95% Value at Risk of the position over the horizon (positive = loss).
    pub var_95: f64,
    /// 95% Conditional VaR (expected shortfall) of the position.
    pub cvar_95: f64,
    /// Greeks of a call struck at the pre-scenario spot.
    pub atm_call: CallGreeks,
}

/// One bucket of the simulated price distribution.
#[derive(Debug, Clone, Serialize)]
pub struct HistogramBin {
    /// Inclusive lower bound of the bucket.
    pub lower: f64,
    /// Upper bound of the bucket (inclusive for the last bucket).
    pub upper: f64,
    /// Number of paths ending in the bucket.
    pub count: usize,
}

/// Output of the `run_scenario` command.
#[derive(Debug, Clone, Serialize)]
pub struct ScenarioResult {
    /// Asset the scenario was applied to.
    pub asset: String,
    /// Scenario that was applied.
    pub kind: ScenarioKind,
    /// Position size in units of the asset.
    pub position: f64,
    /// Immediate mark-to-market P&L of the position caused by the scenario.
    pub pnl_impact: f64,
    /// `pnl_impact` relative to the pre-scenario position notional, in percent.
    pub pnl_impact_pct: f64,
    /// State and risk before the scenario.
    pub base: RiskSnapshot,
    /// State and risk after the scenario.
    pub stressed: RiskSnapshot,
    /// Monte Carlo horizon in days.
    pub horizon_days: usize,
    /// Number of Monte Carlo paths per state.
    pub num_simulations: usize,
    /// Distribution of the simulated post-scenario price at the horizon.
    pub histogram: Vec<HistogramBin>,
}

fn ensure_finite(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("{name} must be a finite number"))
    }
}

fn validate(params: &ScenarioParams) -> Result<(), String> {
    let asset = params.asset.trim();
    if asset.is_empty() || asset.len() > 32 {
        return Err("asset must be a non-empty symbol of at most 32 characters".into());
    }
    for (name, value) in [
        ("spot", params.spot),
        ("volatility_pct", params.volatility_pct),
        ("position", params.position),
        ("price_shock_pct", params.price_shock_pct),
        ("vol_spike_pct", params.vol_spike_pct),
        ("severity", params.severity),
    ] {
        ensure_finite(name, value)?;
    }
    if params.spot <= 0.0 {
        return Err("spot must be greater than 0".into());
    }
    if params.volatility_pct <= 0.0 || params.volatility_pct > 500.0 {
        return Err("volatility_pct must be in (0, 500]".into());
    }
    match params.kind {
        ScenarioKind::Shock => {
            if params.price_shock_pct <= -100.0 || params.price_shock_pct > 1_000.0 {
                return Err("price_shock_pct must be in (-100, 1000]".into());
            }
            let stressed_vol = params.volatility_pct + params.vol_spike_pct;
            if stressed_vol <= 0.0 || stressed_vol > 500.0 {
                return Err("volatility after the spike must be in (0, 500] percent".into());
            }
        }
        ScenarioKind::Crash => {
            // Severity 10 would take the price to zero.
            if !(0.0..10.0).contains(&params.severity) {
                return Err("severity must be in [0, 10)".into());
            }
            if params.volatility_pct + 20.0 * params.severity > 500.0 {
                return Err("volatility after the crash must be at most 500 percent".into());
            }
        }
    }
    if params.horizon_days == 0 || params.horizon_days > MAX_HORIZON_DAYS {
        return Err(format!("horizon_days must be in [1, {MAX_HORIZON_DAYS}]"));
    }
    if !(MIN_SIMULATIONS..=MAX_SIMULATIONS).contains(&params.num_simulations) {
        return Err(format!(
            "num_simulations must be in [{MIN_SIMULATIONS}, {MAX_SIMULATIONS}]"
        ));
    }
    Ok(())
}

/// The engine scenarios that `params` stands for, in fractional units.
fn engine_scenarios(asset: &str, params: &ScenarioParams) -> Vec<Scenario> {
    match params.kind {
        ScenarioKind::Shock => vec![
            Scenario::PriceShock {
                asset: asset.to_string(),
                magnitude: params.price_shock_pct / 100.0,
            },
            Scenario::VolatilitySpike {
                asset: asset.to_string(),
                magnitude: params.vol_spike_pct / 100.0,
            },
        ],
        ScenarioKind::Crash => vec![Scenario::MarketCrash {
            asset: asset.to_string(),
            severity: params.severity,
        }],
    }
}

/// Position-level VaR / CVaR at 95%, using the same tail convention as
/// `MonteCarlo::run` (index `floor(n * 0.05)` of the sorted outcomes) but on
/// the position P&L so that short positions are measured on the upper tail.
fn position_tail_risk(final_prices: &[f64], initial_price: f64, position: f64) -> (f64, f64) {
    let mut pnl: Vec<f64> = final_prices
        .iter()
        .map(|p| position * (p - initial_price))
        .collect();
    pnl.sort_by(|a, b| a.total_cmp(b));
    let idx = (pnl.len() as f64 * 0.05) as usize;
    let var_pnl = pnl[idx];
    let cvar_pnl = if idx > 0 {
        pnl[..idx].iter().sum::<f64>() / idx as f64
    } else {
        var_pnl
    };
    (-var_pnl, -cvar_pnl)
}

fn histogram(values: &[f64], bins: usize) -> Vec<HistogramBin> {
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if values.is_empty() || !min.is_finite() || !max.is_finite() {
        return Vec::new();
    }
    if max <= min {
        return vec![HistogramBin {
            lower: min,
            upper: max,
            count: values.len(),
        }];
    }
    let width = (max - min) / bins as f64;
    let mut counts = vec![0usize; bins];
    for &v in values {
        let idx = (((v - min) / width) as usize).min(bins - 1);
        counts[idx] += 1;
    }
    counts
        .into_iter()
        .enumerate()
        .map(|(i, count)| HistogramBin {
            lower: min + width * i as f64,
            upper: if i + 1 == bins {
                max
            } else {
                min + width * (i + 1) as f64
            },
            count,
        })
        .collect()
}

fn snapshot(
    market: &OptionsMarket,
    asset: &str,
    call_id: &str,
    params: &ScenarioParams,
) -> (RiskSnapshot, Vec<f64>) {
    let spot = market.underlying_price.get(asset).copied().unwrap_or(0.0);
    let vol = market
        .underlying_volatility
        .get(asset)
        .copied()
        .unwrap_or(0.0);
    let mc = MonteCarlo::new(
        params.num_simulations,
        params.horizon_days,
        1.0 / DAYS_PER_YEAR,
    );
    // Zero drift: VaR is measured without assuming an expected return.
    let run = mc.run(spot, 0.0, vol);
    let final_prices: Vec<f64> = run
        .paths
        .iter()
        .filter_map(|path| path.last().copied())
        .collect();
    let (var_95, cvar_95) = position_tail_risk(&final_prices, spot, params.position);
    let atm_call = market
        .greeks
        .get(call_id)
        .map(|g| CallGreeks {
            delta: g.delta,
            gamma: g.gamma,
            vega: g.vega,
        })
        .unwrap_or(CallGreeks {
            delta: 0.0,
            gamma: 0.0,
            vega: 0.0,
        });
    (
        RiskSnapshot {
            spot,
            volatility_pct: vol * 100.0,
            expected_price: run.final_price_mean,
            price_std: run.final_price_std,
            var_95,
            cvar_95,
            atm_call,
        },
        final_prices,
    )
}

/// Applies the requested scenario and measures its impact. Pure and
/// synchronous so it can be unit-tested and run on a blocking thread.
pub fn compute_scenario(params: &ScenarioParams) -> Result<ScenarioResult, String> {
    validate(params)?;
    let asset = params.asset.trim().to_uppercase();

    let mut market = OptionsMarket::new(RISK_FREE_RATE);
    market.set_underlying_price(&asset, params.spot);
    market.set_underlying_volatility(&asset, params.volatility_pct / 100.0);
    let call_id = format!("{asset}-ATM-{ATM_CALL_EXPIRY_DAYS}D-C");
    market.add_contract(OptionContract {
        id: call_id.clone(),
        underlying_symbol: asset.clone(),
        strike: params.spot,
        expiry: ATM_CALL_EXPIRY_DAYS * 24 * 3600,
        contract_type: OptionType::Call,
    });
    market.update_greeks(0);

    // Each engine applies one scenario to its initial market, so combined
    // scenarios are chained through fresh engines.
    let stressed_market = engine_scenarios(&asset, params)
        .iter()
        .fold(market.clone(), |current, scenario| {
            ScenarioEngine::new(current).apply_scenario(scenario)
        });

    let (base, _) = snapshot(&market, &asset, &call_id, params);
    let (stressed, stressed_finals) = snapshot(&stressed_market, &asset, &call_id, params);

    let pnl_impact = params.position * (stressed.spot - base.spot);
    let notional = (params.position * base.spot).abs();
    let pnl_impact_pct = if notional > 0.0 {
        pnl_impact / notional * 100.0
    } else {
        0.0
    };

    Ok(ScenarioResult {
        asset,
        kind: params.kind,
        position: params.position,
        pnl_impact,
        pnl_impact_pct,
        base,
        stressed,
        horizon_days: params.horizon_days,
        num_simulations: params.num_simulations,
        histogram: histogram(&stressed_finals, HISTOGRAM_BINS),
    })
}

/**
 * Runs a stress scenario (price shock + volatility spike, or market crash)
 * against a single-asset position.
 *
 * @param params Asset, pre-scenario spot / volatility, position and scenario inputs.
 * @return The immediate P&L impact, VaR / CVaR before and after the stress,
 *         the ATM call Greeks and the simulated post-stress price distribution.
 */
#[tauri::command]
pub async fn run_scenario(params: ScenarioParams) -> Result<ScenarioResult, String> {
    tauri::async_runtime::spawn_blocking(move || compute_scenario(&params))
        .await
        .map_err(|e| format!("Scenario task failed: {}", e))?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(kind: ScenarioKind) -> ScenarioParams {
        ScenarioParams {
            asset: "btc".into(),
            kind,
            spot: 50_000.0,
            volatility_pct: 50.0,
            position: 2.0,
            price_shock_pct: -20.0,
            vol_spike_pct: 30.0,
            severity: 1.0,
            horizon_days: 10,
            num_simulations: 500,
        }
    }

    #[test]
    fn shock_applies_price_and_vol_through_the_engine() {
        let res = compute_scenario(&params(ScenarioKind::Shock)).unwrap();
        assert_eq!(res.asset, "BTC");
        assert!((res.base.spot - 50_000.0).abs() < 1e-9);
        assert!((res.stressed.spot - 40_000.0).abs() < 1e-6);
        assert!((res.stressed.volatility_pct - 80.0).abs() < 1e-9);
        assert!((res.pnl_impact - -20_000.0).abs() < 1e-6);
        assert!((res.pnl_impact_pct - -20.0).abs() < 1e-9);
        assert!(res.stressed.var_95 > 0.0 && res.base.var_95 > 0.0);
        assert!(res.stressed.cvar_95 >= res.stressed.var_95);
        // The ATM call moves out of the money after a -20% shock.
        assert!(res.stressed.atm_call.delta < res.base.atm_call.delta);
        assert_eq!(res.histogram.len(), HISTOGRAM_BINS);
        let total: usize = res.histogram.iter().map(|b| b.count).sum();
        assert_eq!(total, 500);
    }

    #[test]
    fn crash_uses_engine_severity() {
        let mut p = params(ScenarioKind::Crash);
        p.severity = 2.0;
        let res = compute_scenario(&p).unwrap();
        // Severity 2.0 = -20% price, +40 vol points.
        assert!((res.stressed.spot - 40_000.0).abs() < 1e-6);
        assert!((res.stressed.volatility_pct - 90.0).abs() < 1e-9);
    }

    #[test]
    fn short_position_gains_on_a_drop() {
        let mut p = params(ScenarioKind::Shock);
        p.position = -2.0;
        let res = compute_scenario(&p).unwrap();
        assert!((res.pnl_impact - 20_000.0).abs() < 1e-6);
        assert!((res.pnl_impact_pct - 20.0).abs() < 1e-9);
        assert!(res.stressed.var_95 > 0.0);
    }

    #[test]
    fn tail_risk_matches_monte_carlo_convention_for_longs() {
        let finals: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        let (var, cvar) = position_tail_risk(&finals, 50.0, 1.0);
        // Sorted index 5 -> price 6 -> loss 44; tail mean of prices 1..=5 is 3 -> 47.
        assert!((var - 44.0).abs() < 1e-9);
        assert!((cvar - 47.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let mut p = params(ScenarioKind::Shock);
        p.price_shock_pct = -100.0;
        assert!(compute_scenario(&p).is_err());

        let mut p = params(ScenarioKind::Shock);
        p.spot = f64::NAN;
        assert!(compute_scenario(&p).is_err());

        let mut p = params(ScenarioKind::Crash);
        p.severity = 10.0;
        assert!(compute_scenario(&p).is_err());

        let mut p = params(ScenarioKind::Shock);
        p.num_simulations = 10;
        assert!(compute_scenario(&p).is_err());

        let mut p = params(ScenarioKind::Shock);
        p.asset = "  ".into();
        assert!(compute_scenario(&p).is_err());
    }

    #[test]
    fn histogram_handles_degenerate_input() {
        assert!(histogram(&[], 5).is_empty());
        let single = histogram(&[3.0, 3.0], 5);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].count, 2);
    }
}
