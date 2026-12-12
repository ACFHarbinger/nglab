//! Purged expanding walk-forward splits for time-series backtests.
//!
//! Following López de Prado, *Advances in Financial Machine Learning*:
//! train on the past, evaluate on a later contiguous block, drop the last
//! `purge` train bars whose forward-looking labels would overlap the test
//! window, and leave an `embargo` gap so serial correlation cannot leak.

use super::leakage::{LeakageError, LeakageKind};
use crate::errors::{ArenaError, ArenaResult};

/// One train / test pair on a time-ordered series of length `n`.
///
/// Ranges are half-open: train is `[train_start, train_end)`, test is
/// `[test_start, test_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeSplit {
    /// Inclusive start of the training window.
    pub train_start: usize,
    /// Exclusive end of the training window.
    pub train_end: usize,
    /// Inclusive start of the test window.
    pub test_start: usize,
    /// Exclusive end of the test window.
    pub test_end: usize,
}

impl TimeSplit {
    /// Training index range.
    pub fn train(&self) -> std::ops::Range<usize> {
        self.train_start..self.train_end
    }

    /// Test index range.
    pub fn test(&self) -> std::ops::Range<usize> {
        self.test_start..self.test_end
    }
}

/// Configuration for [`check_split`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitAudit {
    /// Length of the full series.
    pub n: usize,
    /// Bars of embargo required between the last train index (exclusive) and
    /// the first test index. `0` disables the check.
    pub embargo: usize,
    /// Forward-looking label horizon in bars. Train samples whose label would
    /// reach `test.start` must have been purged (`0` disables).
    pub label_horizon: usize,
}

/// Audit a single train/test split for overlap, bounds, purge and embargo.
pub fn check_split(split: &TimeSplit, audit: SplitAudit) -> Result<(), LeakageError> {
    if split.train_end > audit.n || split.test_end > audit.n {
        return Err(LeakageError {
            kind: LeakageKind::IndexOutOfRange,
            index: Some(split.train_end.max(split.test_end)),
            detail: format!(
                "split ends at train={} test={} but n={}",
                split.train_end, split.test_end, audit.n
            ),
        });
    }
    if split.train_start > split.train_end || split.test_start > split.test_end {
        return Err(LeakageError {
            kind: LeakageKind::IndexOutOfRange,
            index: None,
            detail: "split range start exceeds end".to_string(),
        });
    }
    if ranges_overlap(
        split.train_start,
        split.train_end,
        split.test_start,
        split.test_end,
    ) {
        return Err(LeakageError {
            kind: LeakageKind::TrainTestOverlap,
            index: Some(split.test_start),
            detail: format!(
                "train [{}..{}) overlaps test [{}..{})",
                split.train_start, split.train_end, split.test_start, split.test_end
            ),
        });
    }
    if audit.label_horizon > 0 && split.train_end > 0 {
        let last_train = split.train_end - 1;
        if last_train.saturating_add(audit.label_horizon) > split.test_start {
            return Err(LeakageError {
                kind: LeakageKind::UnpurgedLabel,
                index: Some(last_train),
                detail: format!(
                    "train bar {last_train} with label horizon {} reaches past test start {}",
                    audit.label_horizon, split.test_start
                ),
            });
        }
    }
    if audit.embargo > 0 && split.train_end > 0 && split.test_start >= split.train_end {
        let gap = split.test_start.saturating_sub(split.train_end);
        if gap < audit.embargo {
            return Err(LeakageError {
                kind: LeakageKind::MissingEmbargo,
                index: Some(split.train_end),
                detail: format!(
                    "embargo gap {gap} < required {} between train end {} and test start {}",
                    audit.embargo, split.train_end, split.test_start
                ),
            });
        }
    }
    Ok(())
}

fn ranges_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    a0 < b1 && b0 < a1
}

/// Parameters for [`expanding_walk_forward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkForwardConfig {
    /// Number of successive test folds (must be ≥ 1).
    pub n_splits: usize,
    /// Length of each test fold in bars (must be ≥ 1).
    pub test_size: usize,
    /// Bars skipped between the purged train end and the test start.
    pub embargo: usize,
    /// Bars dropped from the end of train so a label of this horizon cannot
    /// reach the test window. Typically equal to the forecast horizon.
    pub purge: usize,
}

impl WalkForwardConfig {
    /// Expanding walk-forward with no embargo or purge.
    pub fn new(n_splits: usize, test_size: usize) -> Self {
        Self {
            n_splits,
            test_size,
            embargo: 0,
            purge: 0,
        }
    }
}

/// Build `n_splits` expanding walk-forward folds on a series of length `n`.
///
/// Fold `k` (0-based, chronological) uses the last
/// `(n_splits - k) * test_size` bars as unused tail plus the current test
/// block, so earlier folds test earlier periods. Training always starts at
/// index 0 (expanding window), ends `purge + embargo` bars before the test
/// start, and is required to be non-empty.
///
/// Every returned split passes [`check_split`] with the same purge/embargo.
pub fn expanding_walk_forward(n: usize, cfg: WalkForwardConfig) -> ArenaResult<Vec<TimeSplit>> {
    if cfg.n_splits == 0 {
        return Err(ArenaError::ValidationError(
            "n_splits must be greater than zero".to_string(),
        ));
    }
    if cfg.test_size == 0 {
        return Err(ArenaError::ValidationError(
            "test_size must be greater than zero".to_string(),
        ));
    }
    let total_test = cfg.n_splits.checked_mul(cfg.test_size).ok_or_else(|| {
        ArenaError::ValidationError("n_splits * test_size overflowed".to_string())
    })?;
    if total_test >= n {
        return Err(ArenaError::ValidationError(format!(
            "need n > n_splits * test_size, got n={n}, n_splits={}, test_size={}",
            cfg.n_splits, cfg.test_size
        )));
    }

    let mut splits = Vec::with_capacity(cfg.n_splits);
    for k in 0..cfg.n_splits {
        let remaining_folds = cfg.n_splits - k;
        let test_end = n - (remaining_folds - 1) * cfg.test_size;
        let test_start = test_end - cfg.test_size;
        let purged_end = test_start
            .saturating_sub(cfg.embargo)
            .saturating_sub(cfg.purge);
        if purged_end == 0 {
            return Err(ArenaError::ValidationError(format!(
                "split {k} would have an empty train window (purge={}, embargo={})",
                cfg.purge, cfg.embargo
            )));
        }
        let split = TimeSplit {
            train_start: 0,
            train_end: purged_end,
            test_start,
            test_end,
        };
        check_split(
            &split,
            SplitAudit {
                n,
                embargo: cfg.embargo,
                label_horizon: cfg.purge,
            },
        )?;
        splits.push(split);
    }
    Ok(splits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::research::leakage::LeakageKind;

    #[test]
    fn rejects_impossible_budgets() {
        assert!(expanding_walk_forward(10, WalkForwardConfig::new(0, 2)).is_err());
        assert!(expanding_walk_forward(10, WalkForwardConfig::new(2, 0)).is_err());
        assert!(expanding_walk_forward(10, WalkForwardConfig::new(5, 2)).is_err());
    }

    #[test]
    fn three_folds_cover_the_tail_without_overlap() {
        let cfg = WalkForwardConfig {
            n_splits: 3,
            test_size: 10,
            embargo: 2,
            purge: 3,
        };
        let splits = expanding_walk_forward(100, cfg).unwrap();
        assert_eq!(splits.len(), 3);
        assert_eq!(splits[0].test(), 70..80);
        assert_eq!(splits[1].test(), 80..90);
        assert_eq!(splits[2].test(), 90..100);
        for s in &splits {
            assert_eq!(s.train_start, 0);
            assert!(s.train_end < s.test_start);
            check_split(
                s,
                SplitAudit {
                    n: 100,
                    embargo: 2,
                    label_horizon: 3,
                },
            )
            .unwrap();
            // Purge + embargo sit between train_end and test_start.
            assert_eq!(s.test_start - s.train_end, 5);
        }
    }

    #[test]
    fn later_folds_have_longer_train_windows() {
        let splits = expanding_walk_forward(50, WalkForwardConfig::new(2, 10)).unwrap();
        assert!(splits[1].train_end > splits[0].train_end);
        assert_eq!(splits[0].train_end, 30);
        assert_eq!(splits[1].train_end, 40);
    }

    #[test]
    fn overlapping_split_is_rejected() {
        let split = TimeSplit {
            train_start: 0,
            train_end: 80,
            test_start: 70,
            test_end: 100,
        };
        let err = check_split(
            &split,
            SplitAudit {
                n: 100,
                embargo: 0,
                label_horizon: 0,
            },
        )
        .unwrap_err();
        assert_eq!(err.kind, LeakageKind::TrainTestOverlap);
    }

    #[test]
    fn unpurged_label_horizon_is_rejected() {
        let split = TimeSplit {
            train_start: 0,
            train_end: 80,
            test_start: 80,
            test_end: 100,
        };
        let err = check_split(
            &split,
            SplitAudit {
                n: 100,
                embargo: 0,
                label_horizon: 5,
            },
        )
        .unwrap_err();
        assert_eq!(err.kind, LeakageKind::UnpurgedLabel);
    }

    #[test]
    fn embargo_gap_is_enforced() {
        let split = TimeSplit {
            train_start: 0,
            train_end: 80,
            test_start: 81,
            test_end: 100,
        };
        let err = check_split(
            &split,
            SplitAudit {
                n: 100,
                embargo: 5,
                label_horizon: 0,
            },
        )
        .unwrap_err();
        assert_eq!(err.kind, LeakageKind::MissingEmbargo);

        let ok = TimeSplit {
            train_start: 0,
            train_end: 80,
            test_start: 85,
            test_end: 100,
        };
        assert!(check_split(
            &ok,
            SplitAudit {
                n: 100,
                embargo: 5,
                label_horizon: 0,
            },
        )
        .is_ok());
    }
}
