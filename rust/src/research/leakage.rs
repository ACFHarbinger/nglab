//! Look-ahead bias and train/test leakage checks.
//!
//! These detectors are the research analogue of a type-checker: they do not
//! trade, they refuse an observation window, a feature/label pair, or a CV
//! split that could let a model see the future.
//!
//! Timing convention used by [`crate::simulation::gym::TradingEnv`]:
//!
//! - `current_step` is the index of the bar the *next* action will execute
//!   against (`prices[current_step]`).
//! - The observation window is `[current_step - lookback, current_step)` —
//!   exclusive of the execution bar, so the agent cannot see the fill price
//!   (or anything later) before it acts.

use crate::errors::{ArenaError, ArenaResult};

/// Kind of leakage / look-ahead finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeakageKind {
    /// An observation index is ≥ the execution bar (`current_step`).
    FuturePriceInObservation,
    /// An observation index is outside the price series.
    IndexOutOfRange,
    /// Observation indices are not in non-decreasing time order.
    NonMonotonicWindow,
    /// A feature window overlaps the label (target) window.
    FeatureLabelOverlap,
    /// Train and test index ranges overlap.
    TrainTestOverlap,
    /// A train sample's forward-looking label reaches into the test set.
    UnpurgedLabel,
    /// No embargo gap between the last train index and the first test index.
    MissingEmbargo,
}

/// A leakage finding with enough context to fail a test or a pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct LeakageError {
    /// Classification.
    pub kind: LeakageKind,
    /// Optional index that triggered the finding.
    pub index: Option<usize>,
    /// Human-readable detail.
    pub detail: String,
}

impl std::fmt::Display for LeakageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}

impl From<LeakageError> for ArenaError {
    fn from(err: LeakageError) -> Self {
        ArenaError::ValidationError(err.to_string())
    }
}

/// Assert that every observation price index is strictly before `current_step`
/// (the next execution bar) and inside `[0, n_prices)`.
///
/// `observed_price_indices` is typically
/// [`TradingEnv::observation_price_indices`](crate::simulation::gym::TradingEnv::observation_price_indices).
pub fn assert_causal_observation(
    current_step: usize,
    n_prices: usize,
    observed_price_indices: &[usize],
) -> Result<(), LeakageError> {
    let mut prev: Option<usize> = None;
    for &idx in observed_price_indices {
        if idx >= n_prices {
            return Err(LeakageError {
                kind: LeakageKind::IndexOutOfRange,
                index: Some(idx),
                detail: format!("observation index {idx} is outside 0..{n_prices}"),
            });
        }
        if idx >= current_step {
            return Err(LeakageError {
                kind: LeakageKind::FuturePriceInObservation,
                index: Some(idx),
                detail: format!(
                    "observation includes price index {idx} which is not before current_step={current_step}"
                ),
            });
        }
        if let Some(p) = prev {
            if idx < p {
                return Err(LeakageError {
                    kind: LeakageKind::NonMonotonicWindow,
                    index: Some(idx),
                    detail: format!("observation indices decreased: {p} → {idx}"),
                });
            }
        }
        prev = Some(idx);
    }
    Ok(())
}

/// A sample whose features live on `[feature_start, feature_end)` and whose
/// label is computed from `[label_start, label_end)` leaks if those ranges
/// overlap (or the label starts before the features end).
///
/// Ranges are half-open. A causal 1-step-ahead label after a lookback window
/// ending at `t` uses `feature_end == label_start == t`.
pub fn check_feature_label_alignment(
    feature_start: usize,
    feature_end: usize,
    label_start: usize,
    label_end: usize,
) -> Result<(), LeakageError> {
    if feature_start > feature_end {
        return Err(LeakageError {
            kind: LeakageKind::FeatureLabelOverlap,
            index: Some(feature_start),
            detail: format!("feature window start {feature_start} > end {feature_end}"),
        });
    }
    if label_start > label_end {
        return Err(LeakageError {
            kind: LeakageKind::FeatureLabelOverlap,
            index: Some(label_start),
            detail: format!("label window start {label_start} > end {label_end}"),
        });
    }
    if feature_end > label_start {
        return Err(LeakageError {
            kind: LeakageKind::FeatureLabelOverlap,
            index: Some(feature_end),
            detail: format!(
                "feature window [{feature_start}, {feature_end}) overlaps label [{label_start}, {label_end})"
            ),
        });
    }
    Ok(())
}

/// Convenience wrapper that maps [`LeakageError`] into [`ArenaResult`].
pub fn require_causal_observation(
    current_step: usize,
    n_prices: usize,
    observed_price_indices: &[usize],
) -> ArenaResult<()> {
    assert_causal_observation(current_step, n_prices, observed_price_indices).map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_window_accepts_strictly_past_indices() {
        assert!(assert_causal_observation(10, 20, &[7, 8, 9]).is_ok());
    }

    #[test]
    fn causal_window_rejects_execution_bar_and_beyond() {
        let err = assert_causal_observation(10, 20, &[8, 9, 10]).unwrap_err();
        assert_eq!(err.kind, LeakageKind::FuturePriceInObservation);
        let err = assert_causal_observation(10, 20, &[11]).unwrap_err();
        assert_eq!(err.kind, LeakageKind::FuturePriceInObservation);
    }

    #[test]
    fn causal_window_rejects_out_of_range_and_reversals() {
        assert_eq!(
            assert_causal_observation(10, 10, &[10]).unwrap_err().kind,
            LeakageKind::IndexOutOfRange
        );
        assert_eq!(
            assert_causal_observation(10, 20, &[9, 8]).unwrap_err().kind,
            LeakageKind::NonMonotonicWindow
        );
    }

    #[test]
    fn feature_label_touching_at_t_is_causal() {
        // Features [0, 10), label [10, 11): the standard 1-step-ahead setup.
        assert!(check_feature_label_alignment(0, 10, 10, 11).is_ok());
    }

    #[test]
    fn overlapping_feature_and_label_is_leakage() {
        let err = check_feature_label_alignment(0, 11, 10, 12).unwrap_err();
        assert_eq!(err.kind, LeakageKind::FeatureLabelOverlap);
    }
}
