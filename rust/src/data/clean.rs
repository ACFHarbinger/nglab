//! Deterministic repairs for historical OHLCV / close series.
//!
//! Cleaning is explicit and documented: the caller chooses a [`CleanPolicy`].
//! The default policy drops unusable bars, sorts by time, keeps the last bar
//! of a duplicate timestamp, and repairs high/low so they bound open/close.
//! Gap filling and return winsorization are off unless requested.

use super::quality::{OhlcvBar, DEFAULT_OUTLIER_Z};
use crate::functions::math::safe_div;

/// Policy for [`clean_ohlcv`] / [`clean_closes`].
#[derive(Debug, Clone, PartialEq)]
pub struct CleanPolicy {
    /// Drop bars with NaN/Inf prices (or closes). Default `true`.
    pub drop_non_finite: bool,
    /// Drop bars with any price ≤ 0 or volume < 0. Default `true`.
    pub drop_non_positive: bool,
    /// Sort bars by timestamp (stable). Default `true`.
    pub sort_by_time: bool,
    /// Keep the last bar when timestamps collide. Default `true`.
    pub drop_duplicate_times: bool,
    /// Set `high = max(o,h,l,c)` and `low = min(o,h,l,c)`. Default `true`.
    pub repair_ohlc: bool,
    /// Insert forward-filled bars across gaps. Default `false`.
    pub fill_gaps: bool,
    /// Expected bar interval in seconds; required when `fill_gaps` is set.
    pub expected_interval_secs: Option<u64>,
    /// Clip simple returns to ± `outlier_z` MAD of the series. Default `false`.
    pub winsorize_returns: bool,
    /// MAD z-score used by winsorization. Default [`DEFAULT_OUTLIER_Z`].
    pub outlier_z: f64,
}

impl Default for CleanPolicy {
    fn default() -> Self {
        Self {
            drop_non_finite: true,
            drop_non_positive: true,
            sort_by_time: true,
            drop_duplicate_times: true,
            repair_ohlc: true,
            fill_gaps: false,
            expected_interval_secs: None,
            winsorize_returns: false,
            outlier_z: DEFAULT_OUTLIER_Z,
        }
    }
}

/// Result of [`clean_ohlcv`].
#[derive(Debug, Clone, PartialEq)]
pub struct CleanedOhlcv {
    /// Bars after the policy was applied, chronological.
    pub bars: Vec<OhlcvBar>,
    /// Number of input bars dropped.
    pub n_dropped: usize,
    /// Number of bars inserted by gap fill.
    pub n_filled: usize,
    /// Number of closes rewritten by winsorization.
    pub n_winsorized: usize,
}

/// Clean an OHLCV series under `policy`.
pub fn clean_ohlcv(bars: &[OhlcvBar], policy: &CleanPolicy) -> CleanedOhlcv {
    let input_len = bars.len();
    let mut out: Vec<OhlcvBar> = bars.to_vec();

    if policy.sort_by_time {
        out.sort_by_key(|b| b.time);
    }

    if policy.drop_duplicate_times {
        let mut kept: Vec<OhlcvBar> = Vec::with_capacity(out.len());
        for bar in out {
            if let Some(prev) = kept.last_mut() {
                if prev.time == bar.time {
                    *prev = bar;
                    continue;
                }
            }
            kept.push(bar);
        }
        out = kept;
    }

    out.retain(|bar| {
        let prices = [bar.open, bar.high, bar.low, bar.close];
        if policy.drop_non_finite
            && (prices.iter().any(|p| !p.is_finite()) || !bar.volume.is_finite())
        {
            return false;
        }
        if policy.drop_non_positive && (prices.iter().any(|p| *p <= 0.0) || bar.volume < 0.0) {
            return false;
        }
        true
    });

    if policy.repair_ohlc {
        for bar in &mut out {
            if !bar.open.is_finite()
                || !bar.high.is_finite()
                || !bar.low.is_finite()
                || !bar.close.is_finite()
            {
                continue;
            }
            let mx = bar.open.max(bar.high).max(bar.low).max(bar.close);
            let mn = bar.open.min(bar.high).min(bar.low).min(bar.close);
            bar.high = mx;
            bar.low = mn;
        }
    }

    let mut n_filled = 0;
    if policy.fill_gaps {
        if let Some(interval) = policy.expected_interval_secs {
            if interval > 0 && out.len() >= 2 {
                let mut filled: Vec<OhlcvBar> = Vec::new();
                for bar in out {
                    let fill_from = filled
                        .last()
                        .map(|prev| (prev.time.saturating_add(interval), prev.close));
                    if let Some((mut t, close)) = fill_from {
                        while t + interval / 2 < bar.time {
                            filled.push(OhlcvBar::new(t, close, close, close, close, 0.0));
                            n_filled += 1;
                            t = t.saturating_add(interval);
                            if filled.len() > input_len.saturating_mul(8) {
                                // Guard against a bogus interval filling forever.
                                break;
                            }
                        }
                    }
                    filled.push(bar);
                }
                out = filled;
            }
        }
    }

    let mut n_winsorized = 0;
    if policy.winsorize_returns && out.len() >= 3 {
        n_winsorized = winsorize_closes(
            &mut out.iter_mut().map(|b| &mut b.close).collect::<Vec<_>>(),
            policy.outlier_z,
        );
        // Keep OHLC consistent with the (possibly) rewritten close.
        if policy.repair_ohlc {
            for bar in &mut out {
                let mx = bar.open.max(bar.high).max(bar.low).max(bar.close);
                let mn = bar.open.min(bar.high).min(bar.low).min(bar.close);
                bar.high = mx;
                bar.low = mn;
            }
        }
    }

    let n_dropped = input_len.saturating_sub(out.len().saturating_sub(n_filled));
    CleanedOhlcv {
        bars: out,
        n_dropped,
        n_filled,
        n_winsorized,
    }
}

/// Clean a close-only series. Non-finite / non-positive values are dropped
/// (no timestamps to sort or fill). Winsorization is applied when requested.
pub fn clean_closes(closes: &[f64], policy: &CleanPolicy) -> Vec<f64> {
    let mut out: Vec<f64> = closes
        .iter()
        .copied()
        .filter(|p| {
            if policy.drop_non_finite && !p.is_finite() {
                return false;
            }
            if policy.drop_non_positive && *p <= 0.0 {
                return false;
            }
            true
        })
        .collect();
    if policy.winsorize_returns && out.len() >= 3 {
        let mut refs: Vec<&mut f64> = out.iter_mut().collect();
        winsorize_closes(&mut refs, policy.outlier_z);
    }
    out
}

fn winsorize_closes(closes: &mut [&mut f64], outlier_z: f64) -> usize {
    if closes.len() < 3 || outlier_z <= 0.0 {
        return 0;
    }
    let values: Vec<f64> = closes.iter().map(|p| **p).collect();
    let mut returns = Vec::with_capacity(values.len().saturating_sub(1));
    for w in values.windows(2) {
        returns.push(safe_div(w[1] - w[0], w[0], 0.0));
    }
    let (med, scaled) = mad_center_scale(&returns);
    if scaled < 1e-12 {
        return 0;
    }
    let cap = outlier_z * scaled;
    let mut n = 0;
    let mut reconstructed = values[0];
    for (i, r) in returns.iter().enumerate() {
        let clipped = r.clamp(med - cap, med + cap);
        reconstructed *= 1.0 + clipped;
        if (clipped - *r).abs() > 1e-15 {
            n += 1;
            *closes[i + 1] = reconstructed;
        } else {
            reconstructed = values[i + 1];
        }
    }
    n
}

fn mad_center_scale(values: &[f64]) -> (f64, f64) {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return (0.0, 0.0);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let mut dev: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
    let mad = dev[dev.len() / 2];
    let mut scaled = mad * 1.4826;
    if scaled < 1e-12 && values.len() >= 2 {
        let mean =
            crate::functions::math::safe_div(values.iter().sum::<f64>(), values.len() as f64, 0.0);
        let var = crate::functions::math::safe_div(
            values.iter().map(|v| (v - mean).powi(2)).sum::<f64>(),
            (values.len() - 1) as f64,
            0.0,
        );
        scaled = var.max(0.0).sqrt();
    }
    (med, scaled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::quality::audit_ohlcv;

    fn bar(t: u64, close: f64) -> OhlcvBar {
        OhlcvBar::new(t, close, close, close, close, 1.0)
    }

    #[test]
    fn drops_nan_and_non_positive_closes() {
        let cleaned = clean_closes(
            &[100.0, f64::NAN, -3.0, 0.0, 101.0],
            &CleanPolicy::default(),
        );
        assert_eq!(cleaned, vec![100.0, 101.0]);
    }

    #[test]
    fn sorts_and_dedups_keeping_last() {
        let bars = vec![bar(20, 2.0), bar(10, 1.0), bar(20, 2.5), bar(30, 3.0)];
        let cleaned = clean_ohlcv(&bars, &CleanPolicy::default());
        let times: Vec<u64> = cleaned.bars.iter().map(|b| b.time).collect();
        assert_eq!(times, vec![10, 20, 30]);
        assert!((cleaned.bars[1].close - 2.5).abs() < 1e-12);
        assert_eq!(cleaned.n_dropped, 1);
    }

    #[test]
    fn repairs_high_below_close() {
        let bars = vec![OhlcvBar::new(0, 10.0, 10.0, 9.0, 11.0, 1.0)];
        let cleaned = clean_ohlcv(&bars, &CleanPolicy::default());
        assert!(cleaned.bars[0].ohlc_consistent());
        assert!((cleaned.bars[0].high - 11.0).abs() < 1e-12);
        let report = audit_ohlcv(&cleaned.bars, None);
        assert!(!report.has_blocking_issues());
    }

    #[test]
    fn fills_a_single_missing_bar() {
        let bars = vec![bar(0, 10.0), bar(120, 12.0)];
        let policy = CleanPolicy {
            fill_gaps: true,
            expected_interval_secs: Some(60),
            ..CleanPolicy::default()
        };
        let cleaned = clean_ohlcv(&bars, &policy);
        assert_eq!(cleaned.bars.len(), 3);
        assert_eq!(cleaned.n_filled, 1);
        assert_eq!(cleaned.bars[1].time, 60);
        assert!((cleaned.bars[1].close - 10.0).abs() < 1e-12);
        assert_eq!(cleaned.bars[1].volume, 0.0);
    }

    #[test]
    fn winsorize_clips_a_spike_without_dropping_the_bar() {
        // Gentle drift so MAD is non-zero, then a 10× spike.
        let mut closes: Vec<f64> = (0..40).map(|i| 100.0 + i as f64 * 0.05).collect();
        closes[20] = 1000.0;
        let policy = CleanPolicy {
            winsorize_returns: true,
            outlier_z: 4.0,
            ..CleanPolicy::default()
        };
        let cleaned = clean_closes(&closes, &policy);
        assert_eq!(cleaned.len(), 40);
        assert!(
            cleaned[20] < 400.0,
            "spike should be clipped, got {}",
            cleaned[20]
        );
        assert!(cleaned[20] > closes[19]);
    }
}
