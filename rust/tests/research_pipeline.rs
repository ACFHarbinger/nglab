//! Integration tests for the offline research pipeline:
//! data quality → causal gym observations → walk-forward splits → evaluation report.

use nglab::data::{audit_ohlcv, clean_ohlcv, CleanPolicy, OhlcvBar};
use nglab::research::{
    assert_causal_observation, expanding_walk_forward, BacktestReport, WalkForwardConfig,
};
use nglab::simulation::gym::TradingEnv;

fn bar(t: u64, close: f64) -> OhlcvBar {
    OhlcvBar::new(t, close, close, close, close, 1.0)
}

#[test]
fn dirty_ohlcv_is_cleaned_then_accepted_by_the_gym() {
    let dirty = vec![
        bar(60, 101.0),
        bar(0, 100.0),
        OhlcvBar::new(120, 102.0, 102.0, 102.0, f64::NAN, 1.0),
        bar(180, 103.0),
    ];
    let cleaned = clean_ohlcv(&dirty, &CleanPolicy::default());
    let report = audit_ohlcv(&cleaned.bars, Some(60));
    assert!(
        !report.has_blocking_issues(),
        "cleaned series still blocked: {:?}",
        report.issues
    );

    let closes: Vec<f64> = cleaned.bars.iter().map(|b| b.close).collect();
    let mut env = TradingEnv::new(10_000.0, 0.0, 2, 20, false, Some(7));
    let loaded = env.load_prices_checked(closes).unwrap();
    assert!(!loaded.has_blocking_issues());
}

#[test]
fn gym_episode_stays_causal_and_produces_a_report() {
    let prices: Vec<f64> = (0..40).map(|i| 100.0 + i as f64).collect();
    let mut env = TradingEnv::new(10_000.0, 0.001, 5, 30, false, Some(7));
    env.load_prices_checked(prices.clone()).unwrap();
    env.reset_rs();

    let mut marks = Vec::new();
    // Bound the loop: a tripped circuit breaker returns without advancing
    // `current_step`, so an unbounded `loop` would hang.
    for _ in 0..40 {
        assert_causal_observation(
            env.current_step(),
            prices.len(),
            &env.observation_price_indices(),
        )
        .expect("look-ahead in observation");

        let idxs = env.observation_price_indices();
        if !idxs.is_empty() {
            let last = *idxs.last().unwrap();
            assert!(
                last < env.current_step(),
                "last obs index {last} >= current_step {}",
                env.current_step()
            );
        }

        let action = if env.current_step().is_multiple_of(4) {
            1
        } else {
            0
        };
        let (_obs, _reward, terminated, truncated, info) = env.step_rs(action);
        marks.push(info.portfolio_value);
        if terminated || truncated {
            break;
        }
    }

    let report = BacktestReport::from_portfolio_values(10_000.0, &marks, 252.0).unwrap();
    assert!(report.n_returns >= 1);
    assert!(report.render().contains("Sharpe="));
    // Uptrend + a few buys should not go bankrupt.
    assert!(report.end_equity > 0.0);
}

#[test]
fn walk_forward_splits_keep_train_strictly_before_test() {
    let cfg = WalkForwardConfig {
        n_splits: 4,
        test_size: 20,
        embargo: 2,
        purge: 3,
    };
    let splits = expanding_walk_forward(200, cfg).unwrap();
    assert_eq!(splits.len(), 4);
    for (i, split) in splits.iter().enumerate() {
        assert!(
            split.train_end + cfg.purge + cfg.embargo <= split.test_start,
            "fold {i}: train_end {} is too close to test_start {}",
            split.train_end,
            split.test_start
        );
        if i > 0 {
            assert_eq!(split.test_start, splits[i - 1].test_end);
        }
    }
}
