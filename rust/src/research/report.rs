//! Evaluation report for a completed backtest / gym episode.
//!
//! Built from an equity curve (portfolio value per bar). Ratios use the same
//! annualization convention as [`crate::simulation::gym::TradingEnv`]: one
//! bar is treated as one trading day when `periods_per_year = 252`.
//!
//! ```text
//! total_return = end / start - 1
//! cagr         = (end / start) ^ (ppy / n_returns) - 1
//! sharpe       = mean(r) / std(r) * sqrt(ppy)
//! sortino      = mean(r) / downside_std(r) * sqrt(ppy)
//! calmar       = cagr / max_drawdown
//! var_95       = -percentile_5(r)   (positive = a loss, matching RiskManager)
//! cvar_95      = -mean(r | r <= percentile_5)
//! ```

use crate::errors::{ArenaError, ArenaResult};
use crate::functions::math::safe_div;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Default bars-per-year used to annualize Sharpe / Sortino / CAGR.
pub const DEFAULT_PERIODS_PER_YEAR: f64 = 252.0;

/// Summary statistics for one historical replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BacktestReport {
    /// Number of equity points supplied (returns = this minus one).
    pub n_bars: usize,
    /// Number of simple returns used in the ratios.
    pub n_returns: usize,
    /// First equity point.
    pub start_equity: f64,
    /// Last equity point.
    pub end_equity: f64,
    /// `end / start - 1`.
    pub total_return: f64,
    /// Annualized compounded return.
    pub cagr: f64,
    /// Annualized volatility of simple returns.
    pub volatility: f64,
    /// Annualized Sharpe ratio (sample std, rf = 0).
    pub sharpe_ratio: f64,
    /// Annualized Sortino ratio (downside deviation vs 0).
    pub sortino_ratio: f64,
    /// CAGR divided by max drawdown.
    pub calmar_ratio: f64,
    /// Maximum peak-to-trough decline as a fraction of the peak (`0..=1`).
    pub max_drawdown: f64,
    /// Longest number of bars spent below the running peak.
    pub max_drawdown_duration: usize,
    /// Fraction of bars with a strictly positive return.
    pub win_rate: f64,
    /// Gross profits / gross losses on bar-to-bar equity deltas.
    pub profit_factor: f64,
    /// 95% historical VaR of simple returns (positive = loss magnitude).
    pub var_95: f64,
    /// 95% CVaR / expected shortfall of simple returns (positive = loss).
    pub cvar_95: f64,
    /// Best single-bar simple return.
    pub best_bar: f64,
    /// Worst single-bar simple return.
    pub worst_bar: f64,
}

impl BacktestReport {
    /// Build a report from an equity curve.
    ///
    /// `periods_per_year` annualizes Sharpe, Sortino, volatility and CAGR.
    /// Pass [`DEFAULT_PERIODS_PER_YEAR`] for daily bars.
    pub fn from_equity(equity: &[f64], periods_per_year: f64) -> ArenaResult<Self> {
        if equity.len() < 2 {
            return Err(ArenaError::DataLoading(
                "equity curve needs at least two points".to_string(),
            ));
        }
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(ArenaError::ValidationError(
                "periods_per_year must be positive and finite".to_string(),
            ));
        }
        let start_equity = equity[0];
        let end_equity = *equity.last().unwrap_or(&0.0);
        if !start_equity.is_finite() || start_equity == 0.0 {
            return Err(ArenaError::DataLoading(
                "start equity must be finite and non-zero".to_string(),
            ));
        }
        if equity.iter().any(|v| !v.is_finite()) {
            return Err(ArenaError::DataLoading(
                "equity curve contains non-finite values".to_string(),
            ));
        }

        let mut returns = Vec::with_capacity(equity.len() - 1);
        for w in equity.windows(2) {
            returns.push(safe_div(w[1] - w[0], w[0], 0.0));
        }

        let n_returns = returns.len();
        let mean = safe_div(returns.iter().sum::<f64>(), n_returns as f64, 0.0);
        let variance = if n_returns >= 2 {
            safe_div(
                returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>(),
                (n_returns - 1) as f64,
                0.0,
            )
        } else {
            0.0
        };
        let std = variance.max(0.0).sqrt();
        let sqrt_ppy = periods_per_year.sqrt();
        let volatility = std * sqrt_ppy;
        let sharpe_ratio = safe_div(mean, std, 0.0) * sqrt_ppy;

        let downside_sq: f64 = returns
            .iter()
            .map(|r| {
                let d = r.min(0.0);
                d * d
            })
            .sum();
        let downside_std = safe_div(downside_sq, n_returns as f64, 0.0).sqrt();
        let sortino_ratio = safe_div(mean, downside_std, 0.0) * sqrt_ppy;

        let (max_drawdown, max_drawdown_duration) = max_drawdown_stats(equity);

        let total_return = safe_div(end_equity, start_equity, 1.0) - 1.0;
        let years = safe_div(n_returns as f64, periods_per_year, 0.0);
        let cagr = if years > 0.0 && start_equity > 0.0 && end_equity >= 0.0 {
            safe_div(end_equity, start_equity, 1.0).powf(safe_div(1.0, years, 0.0)) - 1.0
        } else if end_equity < 0.0 {
            -1.0
        } else {
            0.0
        };
        let calmar_ratio = safe_div(cagr, max_drawdown, 0.0);

        let wins = returns.iter().filter(|r| **r > 0.0).count();
        let win_rate = safe_div(wins as f64, n_returns as f64, 0.0);

        let mut gross_profit = 0.0;
        let mut gross_loss = 0.0;
        for w in equity.windows(2) {
            let delta = w[1] - w[0];
            if delta > 0.0 {
                gross_profit += delta;
            } else {
                gross_loss += -delta;
            }
        }
        let profit_factor = safe_div(gross_profit, gross_loss, 0.0);

        let (var_95, cvar_95) = historical_var_cvar(&returns);
        let best_bar = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let worst_bar = returns.iter().copied().fold(f64::INFINITY, f64::min);

        Ok(Self {
            n_bars: equity.len(),
            n_returns,
            start_equity,
            end_equity,
            total_return,
            cagr,
            volatility,
            sharpe_ratio,
            sortino_ratio,
            calmar_ratio,
            max_drawdown,
            max_drawdown_duration,
            win_rate,
            profit_factor,
            var_95,
            cvar_95,
            best_bar,
            worst_bar,
        })
    }

    /// Build a report from successive portfolio marks, prepending
    /// `initial_capital` so the first step's return is included.
    pub fn from_portfolio_values(
        initial_capital: f64,
        values: &[f64],
        periods_per_year: f64,
    ) -> ArenaResult<Self> {
        if values.is_empty() {
            return Err(ArenaError::DataLoading(
                "no portfolio values to evaluate".to_string(),
            ));
        }
        let mut equity = Vec::with_capacity(values.len() + 1);
        equity.push(initial_capital);
        equity.extend_from_slice(values);
        Self::from_equity(&equity, periods_per_year)
    }

    /// Multi-line, log-friendly rendering of the headline ratios.
    pub fn render(&self) -> String {
        format!(
            "BacktestReport\n\
             bars={} returns={}\n\
             equity {:.4} → {:.4}  total_return={:.2}%  CAGR={:.2}%\n\
             Sharpe={:.3}  Sortino={:.3}  Calmar={:.3}\n\
             vol={:.2}%  maxDD={:.2}% ({} bars)  win_rate={:.2}%\n\
             profit_factor={:.3}  VaR95={:.2}%  CVaR95={:.2}%\n\
             best_bar={:.2}%  worst_bar={:.2}%",
            self.n_bars,
            self.n_returns,
            self.start_equity,
            self.end_equity,
            self.total_return * 100.0,
            self.cagr * 100.0,
            self.sharpe_ratio,
            self.sortino_ratio,
            self.calmar_ratio,
            self.volatility * 100.0,
            self.max_drawdown * 100.0,
            self.max_drawdown_duration,
            self.win_rate * 100.0,
            self.profit_factor,
            self.var_95 * 100.0,
            self.cvar_95 * 100.0,
            self.best_bar * 100.0,
            self.worst_bar * 100.0,
        )
    }
}

fn max_drawdown_stats(equity: &[f64]) -> (f64, usize) {
    let mut peak = equity[0];
    let mut max_dd = 0.0;
    let mut duration = 0usize;
    let mut max_duration = 0usize;
    for &v in equity {
        if v >= peak {
            peak = v;
            duration = 0;
        } else {
            duration += 1;
            max_duration = max_duration.max(duration);
            if peak > 0.0 {
                let dd = safe_div(peak - v, peak, 0.0);
                if dd > max_dd {
                    max_dd = dd;
                }
            }
        }
    }
    (max_dd, max_duration)
}

fn historical_var_cvar(returns: &[f64]) -> (f64, f64) {
    if returns.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted = returns.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    // Inclusive 5th percentile, matching RiskManager's ordering.
    let idx = ((sorted.len() as f64) * 0.05).floor() as usize;
    let idx = idx.min(sorted.len() - 1);
    let q = sorted[idx];
    let tail = &sorted[..=idx];
    let cvar_raw = safe_div(tail.iter().sum::<f64>(), tail.len() as f64, 0.0);
    (q.min(0.0).abs(), cvar_raw.min(0.0).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_or_non_finite_curves() {
        assert!(BacktestReport::from_equity(&[100.0], 252.0).is_err());
        assert!(BacktestReport::from_equity(&[100.0, f64::NAN], 252.0).is_err());
        assert!(BacktestReport::from_equity(&[100.0, 110.0], 0.0).is_err());
    }

    #[test]
    fn uptrend_has_positive_return_and_zero_drawdown() {
        let equity: Vec<f64> = (0..11).map(|i| 100.0 + i as f64).collect();
        let report = BacktestReport::from_equity(&equity, 252.0).unwrap();
        assert!((report.total_return - 0.10).abs() < 1e-12);
        assert_eq!(report.max_drawdown, 0.0);
        assert_eq!(report.max_drawdown_duration, 0);
        assert_eq!(report.win_rate, 1.0);
        assert!(report.sharpe_ratio > 0.0);
        // No negative bars: downside deviation is 0, so Sortino is reported as 0
        // (undefined) rather than +Inf, matching profit_factor when there are
        // no losses.
        assert_eq!(report.sortino_ratio, 0.0);
        assert_eq!(report.profit_factor, 0.0); // no losses → safe_div fallback
        assert!(report.best_bar > 0.0);
        assert!(report.worst_bar > 0.0);
    }

    #[test]
    fn known_drawdown_and_win_rate() {
        // 100 → 110 (peak) → 99 (10% from peak is 11/110) → 115
        let equity = [100.0, 110.0, 99.0, 115.0];
        let report = BacktestReport::from_equity(&equity, 252.0).unwrap();
        let expected_dd = (110.0 - 99.0) / 110.0;
        assert!((report.max_drawdown - expected_dd).abs() < 1e-12);
        assert_eq!(report.max_drawdown_duration, 1);
        assert!((report.win_rate - 2.0 / 3.0).abs() < 1e-12);
        assert!(report.profit_factor > 1.0);
        assert!((report.end_equity - 115.0).abs() < 1e-12);
        assert!(report.render().contains("Sharpe="));
    }

    #[test]
    fn var_is_a_positive_loss_on_a_crash_bar() {
        let mut equity = vec![100.0; 20];
        equity[10] = 50.0; // -50% then recovers to 100
        for v in equity.iter_mut().take(20).skip(11) {
            *v = 100.0;
        }
        let report = BacktestReport::from_equity(&equity, 252.0).unwrap();
        assert!(report.var_95 > 0.0);
        assert!(report.cvar_95 >= report.var_95 - 1e-12);
        assert!(report.worst_bar < -0.4);
    }

    #[test]
    fn from_portfolio_values_prepends_initial_capital() {
        let report = BacktestReport::from_portfolio_values(100.0, &[101.0, 102.0], 252.0).unwrap();
        assert_eq!(report.n_bars, 3);
        assert!((report.total_return - 0.02).abs() < 1e-12);
    }
}
