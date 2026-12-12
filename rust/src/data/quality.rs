//! Read-only quality audit for historical price series.
//!
//! The auditor never mutates input. Blocking issues ([`Severity::Error`]) mean
//! the series is unsafe to backtest: empty, non-finite, non-positive prices,
//! OHLC contradictions, or timestamps that go backwards. Warnings (gaps,
//! duplicates, fat-tail returns) are reported so a caller can decide.

use crate::functions::math::safe_div;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// One OHLCV bar used by the offline data pipeline.
///
/// Independent of the live [`crate::web::exchanges::CustomerCandle`] type so
/// this module has no exchange / network dependency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct OhlcvBar {
    /// Interval start, Unix seconds.
    pub time: u64,
    /// Open price.
    pub open: f64,
    /// High price.
    pub high: f64,
    /// Low price.
    pub low: f64,
    /// Close price.
    pub close: f64,
    /// Traded volume in base units (may be 0).
    pub volume: f64,
}

impl OhlcvBar {
    /// Construct a bar from the six OHLCV fields.
    pub fn new(time: u64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
        Self {
            time,
            open,
            high,
            low,
            close,
            volume,
        }
    }

    /// True when every price is finite and strictly positive and
    /// `high >= max(open, close, low)` and `low <= min(open, close, high)`.
    pub fn ohlc_consistent(&self) -> bool {
        let prices = [self.open, self.high, self.low, self.close];
        if prices.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return false;
        }
        let max_oc = self.open.max(self.close);
        let min_oc = self.open.min(self.close);
        self.high + 1e-12 >= max_oc && self.low - 1e-12 <= min_oc && self.high >= self.low
    }
}

/// How serious a quality finding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub enum Severity {
    /// The series must not be used for a backtest until repaired.
    Error,
    /// Informational; the series is usable but the finding should be logged.
    Warning,
}

/// Kind of data-quality finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub enum QualityIssueKind {
    /// No bars / closes were supplied.
    Empty,
    /// NaN or ±Inf in a price or volume field.
    NonFinite,
    /// Price ≤ 0 (volume < 0 is also flagged here).
    NonPositive,
    /// High/low do not bound open/close, or high < low.
    OhlcInconsistent,
    /// A timestamp is strictly less than the previous bar.
    TimeReversal,
    /// Two consecutive bars share the same timestamp.
    DuplicateTimestamp,
    /// Gap larger than 1.5× the expected interval.
    Gap,
    /// Simple return is a robust (MAD) outlier.
    ReturnOutlier,
}

/// One finding produced by [`audit_ohlcv`] or [`audit_closes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct QualityIssue {
    /// Blocking vs informational.
    pub severity: Severity,
    /// What was wrong.
    pub kind: QualityIssueKind,
    /// Bar index in the original series, if applicable.
    pub index: Option<usize>,
    /// Human-readable detail.
    pub detail: String,
}

/// Summary of an audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct DataQualityReport {
    /// Number of bars (or closes) inspected.
    pub n_bars: usize,
    /// Findings, in index order.
    pub issues: Vec<QualityIssue>,
    /// Count of [`Severity::Error`] findings.
    pub n_errors: usize,
    /// Count of [`Severity::Warning`] findings.
    pub n_warnings: usize,
    /// Completeness in `[0, 1]`: 1 means no missing bars relative to the
    /// expected interval. `None` when no interval was provided.
    pub completeness: Option<f64>,
}

impl DataQualityReport {
    /// True when any finding is blocking.
    pub fn has_blocking_issues(&self) -> bool {
        self.n_errors > 0
    }

    /// One-line summary suitable for logs and `ArenaError::DataLoading`.
    pub fn summary(&self) -> String {
        format!(
            "data quality: {} bars, {} error(s), {} warning(s){}",
            self.n_bars,
            self.n_errors,
            self.n_warnings,
            match self.completeness {
                Some(c) => format!(", completeness={c:.3}"),
                None => String::new(),
            }
        )
    }
}

/// Default MAD z-score above which a simple return is an outlier warning.
pub const DEFAULT_OUTLIER_Z: f64 = 8.0;

/// Audit a close-only series (no timestamps).
pub fn audit_closes(closes: &[f64]) -> DataQualityReport {
    audit_closes_with_outliers(closes, DEFAULT_OUTLIER_Z)
}

/// Audit a close-only series with a caller-supplied MAD z-threshold.
pub fn audit_closes_with_outliers(closes: &[f64], outlier_z: f64) -> DataQualityReport {
    let mut issues = Vec::new();
    if closes.is_empty() {
        issues.push(QualityIssue {
            severity: Severity::Error,
            kind: QualityIssueKind::Empty,
            index: None,
            detail: "close series is empty".to_string(),
        });
        return finish(0, issues, None);
    }

    for (i, price) in closes.iter().enumerate() {
        if !price.is_finite() {
            issues.push(QualityIssue {
                severity: Severity::Error,
                kind: QualityIssueKind::NonFinite,
                index: Some(i),
                detail: format!("non-finite close at index {i}: {price}"),
            });
        } else if *price <= 0.0 {
            issues.push(QualityIssue {
                severity: Severity::Error,
                kind: QualityIssueKind::NonPositive,
                index: Some(i),
                detail: format!("non-positive close at index {i}: {price}"),
            });
        }
    }

    push_return_outliers(closes, outlier_z, &mut issues);
    finish(closes.len(), issues, None)
}

/// Audit an OHLCV series.
///
/// When `expected_interval_secs` is `Some`, gaps larger than 1.5× that
/// interval are warned and `completeness` is computed against the span.
pub fn audit_ohlcv(bars: &[OhlcvBar], expected_interval_secs: Option<u64>) -> DataQualityReport {
    audit_ohlcv_with_outliers(bars, expected_interval_secs, DEFAULT_OUTLIER_Z)
}

/// Audit an OHLCV series with a caller-supplied MAD z-threshold.
pub fn audit_ohlcv_with_outliers(
    bars: &[OhlcvBar],
    expected_interval_secs: Option<u64>,
    outlier_z: f64,
) -> DataQualityReport {
    let mut issues = Vec::new();
    if bars.is_empty() {
        issues.push(QualityIssue {
            severity: Severity::Error,
            kind: QualityIssueKind::Empty,
            index: None,
            detail: "OHLCV series is empty".to_string(),
        });
        return finish(0, issues, None);
    }

    for (i, bar) in bars.iter().enumerate() {
        let prices = [bar.open, bar.high, bar.low, bar.close];
        if prices.iter().any(|p| !p.is_finite()) || !bar.volume.is_finite() {
            issues.push(QualityIssue {
                severity: Severity::Error,
                kind: QualityIssueKind::NonFinite,
                index: Some(i),
                detail: format!("non-finite OHLCV at index {i}"),
            });
            continue;
        }
        if prices.iter().any(|p| *p <= 0.0) || bar.volume < 0.0 {
            issues.push(QualityIssue {
                severity: Severity::Error,
                kind: QualityIssueKind::NonPositive,
                index: Some(i),
                detail: format!("non-positive price or negative volume at index {i}"),
            });
        }
        if !bar.ohlc_consistent() {
            issues.push(QualityIssue {
                severity: Severity::Error,
                kind: QualityIssueKind::OhlcInconsistent,
                index: Some(i),
                detail: format!(
                    "OHLC inconsistency at index {i}: o={} h={} l={} c={}",
                    bar.open, bar.high, bar.low, bar.close
                ),
            });
        }
        if i > 0 {
            let prev = bars[i - 1].time;
            if bar.time < prev {
                issues.push(QualityIssue {
                    severity: Severity::Error,
                    kind: QualityIssueKind::TimeReversal,
                    index: Some(i),
                    detail: format!("timestamp {} precedes previous {}", bar.time, prev),
                });
            } else if bar.time == prev {
                issues.push(QualityIssue {
                    severity: Severity::Warning,
                    kind: QualityIssueKind::DuplicateTimestamp,
                    index: Some(i),
                    detail: format!("duplicate timestamp {} at index {i}", bar.time),
                });
            } else if let Some(interval) = expected_interval_secs {
                let delta = bar.time.saturating_sub(prev);
                let limit = interval.saturating_mul(3).div_ceil(2); // 1.5×
                if delta > limit {
                    issues.push(QualityIssue {
                        severity: Severity::Warning,
                        kind: QualityIssueKind::Gap,
                        index: Some(i),
                        detail: format!(
                            "gap of {delta}s between {} and {} (expected {interval}s)",
                            prev, bar.time
                        ),
                    });
                }
            }
        }
    }

    let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
    push_return_outliers(&closes, outlier_z, &mut issues);

    let completeness = expected_interval_secs.and_then(|interval| {
        if interval == 0 || bars.len() < 2 {
            return None;
        }
        let span = bars.last()?.time.saturating_sub(bars.first()?.time);
        let expected = (span / interval) + 1;
        if expected == 0 {
            return None;
        }
        Some(safe_div(bars.len() as f64, expected as f64, 0.0).min(1.0))
    });

    finish(bars.len(), issues, completeness)
}

fn push_return_outliers(closes: &[f64], outlier_z: f64, issues: &mut Vec<QualityIssue>) {
    if outlier_z <= 0.0 || closes.len() < 3 {
        return;
    }
    let mut returns = Vec::new();
    for w in closes.windows(2) {
        if w[0].is_finite() && w[0] > 0.0 && w[1].is_finite() {
            returns.push(safe_div(w[1] - w[0], w[0], 0.0));
        } else {
            returns.push(0.0);
        }
    }
    let zscores = mad_z(&returns);
    for (i, z) in zscores.iter().enumerate() {
        if z.is_finite() && z.abs() > outlier_z {
            issues.push(QualityIssue {
                severity: Severity::Warning,
                kind: QualityIssueKind::ReturnOutlier,
                index: Some(i + 1),
                detail: format!(
                    "return outlier at index {}: r={:.6}, MAD-z={:.2}",
                    i + 1,
                    returns[i],
                    z
                ),
            });
        }
    }
}

fn finish(
    n_bars: usize,
    issues: Vec<QualityIssue>,
    completeness: Option<f64>,
) -> DataQualityReport {
    let n_errors = issues
        .iter()
        .filter(|i| i.severity == Severity::Error)
        .count();
    let n_warnings = issues
        .iter()
        .filter(|i| i.severity == Severity::Warning)
        .count();
    DataQualityReport {
        n_bars,
        issues,
        n_errors,
        n_warnings,
        completeness,
    }
}

/// Robust z-scores via median absolute deviation. Scale factor 1.4826 makes
/// MAD comparable to a Gaussian σ. Zero MAD yields z = 0 (no outliers).
fn mad_z(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return vec![0.0; values.len()];
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = percentile_sorted(&sorted, 0.5);
    let mut finite_dev: Vec<f64> = values
        .iter()
        .map(|v| (v - med).abs())
        .filter(|v| v.is_finite())
        .collect();
    finite_dev.sort_by(|a, b| a.total_cmp(b));
    let mad = percentile_sorted(&finite_dev, 0.5);
    let mut scaled = mad * 1.4826;
    if scaled < 1e-12 {
        // Constant series (MAD = 0) with a few spikes: fall back to sample std
        // so those spikes still show up as outliers.
        scaled = sample_std(values);
    }
    if scaled < 1e-12 {
        return vec![0.0; values.len()];
    }
    values
        .iter()
        .map(|v| safe_div(v - med, scaled, 0.0))
        .collect()
}

fn sample_std(values: &[f64]) -> f64 {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return 0.0;
    }
    let mean = safe_div(finite.iter().sum::<f64>(), finite.len() as f64, 0.0);
    let var = safe_div(
        finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>(),
        (finite.len() - 1) as f64,
        0.0,
    );
    var.max(0.0).sqrt()
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = pos - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(t: u64, close: f64) -> OhlcvBar {
        OhlcvBar::new(t, close, close, close, close, 1.0)
    }

    #[test]
    fn empty_series_is_blocking() {
        let report = audit_closes(&[]);
        assert!(report.has_blocking_issues());
        assert_eq!(report.issues[0].kind, QualityIssueKind::Empty);
    }

    #[test]
    fn nan_and_non_positive_are_errors() {
        let report = audit_closes(&[100.0, f64::NAN, -1.0, 0.0, 101.0]);
        assert_eq!(report.n_errors, 3);
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::NonFinite));
        assert_eq!(
            report
                .issues
                .iter()
                .filter(|i| i.kind == QualityIssueKind::NonPositive)
                .count(),
            2
        );
    }

    #[test]
    fn clean_monotonic_series_has_no_issues() {
        let closes: Vec<f64> = (0..50).map(|i| 100.0 + i as f64 * 0.1).collect();
        let report = audit_closes(&closes);
        assert!(!report.has_blocking_issues());
        assert_eq!(report.n_warnings, 0);
    }

    #[test]
    fn ohlc_high_below_close_is_inconsistent() {
        let bars = vec![OhlcvBar::new(0, 10.0, 10.0, 9.0, 11.0, 1.0)];
        let report = audit_ohlcv(&bars, None);
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::OhlcInconsistent));
    }

    #[test]
    fn time_reversal_is_an_error_and_gap_is_a_warning() {
        let bars = vec![bar(100, 10.0), bar(90, 11.0), bar(200, 12.0)];
        let report = audit_ohlcv(&bars, Some(10));
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::TimeReversal && i.severity == Severity::Error));
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::Gap && i.severity == Severity::Warning));
    }

    #[test]
    fn duplicate_timestamp_is_a_warning() {
        let bars = vec![bar(10, 1.0), bar(10, 1.1)];
        let report = audit_ohlcv(&bars, None);
        assert!(!report.has_blocking_issues());
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::DuplicateTimestamp));
    }

    #[test]
    fn completeness_penalizes_missing_bars() {
        // 0, 60, 180: one 60s bar missing in a 180s span → expected 4, got 3.
        let bars = vec![bar(0, 1.0), bar(60, 1.0), bar(180, 1.0)];
        let report = audit_ohlcv(&bars, Some(60));
        let c = report.completeness.expect("interval given");
        assert!((c - 0.75).abs() < 1e-9, "completeness {c}");
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::Gap));
    }

    #[test]
    fn single_spike_is_a_return_outlier() {
        let mut closes = vec![100.0; 30];
        closes[15] = 400.0; // +300% then mean-reverts
        let report = audit_closes_with_outliers(&closes, 4.0);
        assert!(!report.has_blocking_issues());
        assert!(report
            .issues
            .iter()
            .any(|i| i.kind == QualityIssueKind::ReturnOutlier && i.index == Some(15)));
    }

    #[test]
    fn ohlc_consistent_accepts_equal_prices() {
        assert!(bar(0, 42.0).ohlc_consistent());
    }
}
