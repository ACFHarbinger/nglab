/*!
 * Tauri backend logic for the NGLab dashboard.
 *
 * This module coordinates the interaction between the Rust simulation
 * arena and the React frontend via Tauri commands and events.
 */

pub mod commands;
pub mod state;

use crate::commands::auth::AuthState;
use crate::commands::hub::HubState;
use crate::commands::vault::VaultState;
use crate::state::ArenaState;
use nglab::simulation::gym::TradingEnv;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex as StdMutex};
use tauri::Manager;
use tokio::sync::Mutex as TokioMutex;

/**
 * Entry point for the Tauri application library.
 *
 * Initializes the global application state, configures the Tauri builder
 * with necessary plugins and invoke handlers, and starts the application run loop.
 */
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Initialize TradingEnv with default parameters and fixed seed for reproducibility
    let env = TradingEnv::new(10000.0, 0.001, 30, 1000, false, Some(42));

    let state = ArenaState {
        env: StdMutex::new(env),
        running: StdMutex::new(false),
        ws_running: Arc::new(AtomicBool::new(false)),
        debug_mode: Arc::new(AtomicBool::new(false)),
        active_model: StdMutex::new(None),
    };

    let paper_account = nglab::simulation::paper_trading::PaperAccount::load("paper_account.json")
        .unwrap_or_else(|_| nglab::simulation::paper_trading::PaperAccount::default());

    tauri::Builder::default()
        .manage(state)
        .manage(AuthState::default())
        .manage(HubState::default())
        .manage(VaultState::default())
        .manage(commands::notifications::AlertState::default())
        .manage(state::PaperState {
            account: StdMutex::new(paper_account),
            active: Arc::new(AtomicBool::new(false)),
        })
        .manage(TokioMutex::new(
            nglab::web::exchanges::manager::ExchangeManager::new(),
        ))
        .invoke_handler(tauri::generate_handler![
            commands::simulation::start_simulation,
            commands::simulation::stop_simulation,
            commands::paper_trading::get_paper_account,
            commands::paper_trading::reset_paper_account,
            commands::paper_trading::toggle_paper_mode,
            commands::paper_trading::is_paper_mode_active,
            commands::trade::submit_limit_order,
            commands::trade::submit_fok_order,
            commands::trade::submit_ioc_order,
            commands::trade::submit_bracket_order,
            commands::trade::submit_pegged_order,
            commands::trade::submit_algo_order,
            commands::trade::submit_spread_order,
            commands::trade::start_market_maker,
            commands::trade::stop_market_maker,
            commands::scraping::scrape_polymarket,
            commands::streaming::stream_polymarket_prices,
            commands::streaming::stop_polymarket_stream,
            commands::scraping::resolve_polymarket_id,
            commands::pricing::pricing_rbergomi,
            commands::pricing::pricing_black_scholes,
            commands::pricing::pricing_credit_risk,
            commands::pricing::pricing_rough_heston,
            commands::scenarios::run_scenario,
            commands::moon::run_arima,
            commands::moon::run_garch,
            commands::moon::run_holt_winters,
            commands::moon::run_prophet,
            commands::inference::list_trained_models,
            commands::inference::predict_trained_model,
            commands::inference::set_active_model,
            commands::inference::get_active_model,
            commands::inference::train_model,
            commands::inference::list_csv_columns,
            commands::inference::get_model_details,
            commands::inference::get_model_documentation,
            commands::auth::create_account,
            commands::auth::login,
            commands::auth::logout,
            commands::auth::get_current_user,
            commands::vault::unlock_vault,
            commands::vault::lock_vault,
            commands::vault::is_vault_unlocked,
            commands::vault::add_vault_secret,
            commands::vault::list_vault_secrets,
            commands::vault::get_vault_secret,
            commands::vault::delete_vault_secret,
            commands::vault::add_favorite,
            commands::vault::remove_favorite,
            commands::vault::get_favorites,
            commands::integrations::save_polymarket_integration,
            commands::integrations::save_exchange_integration,
            commands::integrations::list_integrations,
            commands::integrations::delete_integration,
            commands::integrations::get_trending_markets,
            commands::integrations::search_polymarket_markets,
            commands::integrations::get_open_polymarket_markets,
            commands::integrations::get_public_polymarket_markets,
            commands::integrations::search_public_polymarket_markets,
            commands::notifications::add_alert,
            commands::notifications::get_alerts,
            commands::notifications::clear_notifications,
            commands::notifications::get_notifications,
            commands::health::health_check,
            commands::health::get_system_info,
            commands::health::set_debug_mode,
            commands::health::get_memory_usage,
            commands::hub::hub_start,
            commands::hub::hub_stop,
            commands::hub::hub_status,
            commands::exchanges::list_exchanges,
            commands::exchanges::get_active_exchange,
            commands::exchanges::set_active_exchange,
            commands::exchanges::search_exchange_markets,
            commands::exchanges::get_exchange_market_data,
            commands::exchanges::reconnect_exchanges,
            commands::datasets::list_datasets,
            commands::datasets::delete_dataset
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| {
            #[allow(clippy::single_match)]
            match event {
                tauri::RunEvent::ExitRequested { .. } => {
                    if let Ok(mut running) = app_handle.state::<ArenaState>().running.lock() {
                        *running = false;
                    }
                }
                tauri::RunEvent::Exit => {
                    // SIGTERM the supervised daemons instead of orphaning them.
                    let hub = app_handle.state::<HubState>();
                    tauri::async_runtime::block_on(hub.shutdown());
                }
                _ => {}
            }
        });
}
