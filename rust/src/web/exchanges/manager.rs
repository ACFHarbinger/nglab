//! Registry of exchange adapters with a single "active" selection.
//!
//! The desktop app keeps one [`ExchangeManager`] in Tauri managed state. Most
//! exchange commands act on the active adapter. Cross-venue views (such as
//! comparing one symbol's price everywhere) iterate over
//! [`ExchangeManager::get_all_exchanges`].
//!
//! Callers should clone the adapter handle, release the manager lock, and only
//! then lock the adapter. That way a slow network call on one venue does not
//! block switching or listing exchanges.

use super::binance::Binance;
use super::deribit::Deribit;
use super::kraken::Kraken;
use super::polymarket_adapter::PolymarketAdapter;
use super::Exchange;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Owns one shared instance of every [`Exchange`] adapter and tracks which one
/// is active.
///
/// Adapters are stored as `Arc<tokio::sync::Mutex<dyn Exchange>>` so a handle
/// can outlive the manager lock and be held across `.await` points.
pub struct ExchangeManager {
    // Keyed by the adapter's display name (`Exchange::name`).
    exchanges: HashMap<String, Arc<Mutex<dyn Exchange>>>,
    // Invariant: always a key of `exchanges` (set in `new`, and only changed
    // by `set_active_exchange` after a membership check).
    active_exchange_name: String,
}

impl ExchangeManager {
    /// Builds the registry with the Binance, Polymarket, Kraken and Deribit
    /// adapters, with Polymarket active.
    ///
    /// Performs no network I/O. Adapters start without credentials; see
    /// [`ExchangeManager::connect_all_from_vault`].
    pub fn new() -> Self {
        let mut exchanges: HashMap<String, Arc<Mutex<dyn Exchange>>> = HashMap::new();

        // Register Binance
        exchanges.insert("Binance".to_string(), Arc::new(Mutex::new(Binance::new())));

        // Register Polymarket
        exchanges.insert(
            "Polymarket".to_string(),
            Arc::new(Mutex::new(PolymarketAdapter::new())),
        );

        // Register Kraken
        exchanges.insert("Kraken".to_string(), Arc::new(Mutex::new(Kraken::new())));

        // Register Deribit
        exchanges.insert("Deribit".to_string(), Arc::new(Mutex::new(Deribit::new())));

        Self {
            exchanges,
            active_exchange_name: "Polymarket".to_string(), // Default
        }
    }

    /// Returns the names of all registered exchanges, sorted alphabetically.
    pub fn list_exchanges(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.exchanges.keys().cloned().collect();
        keys.sort();
        keys
    }

    /// Makes the exchange registered as `name` the active one.
    ///
    /// `name` must match a registered name exactly (case-sensitive), as
    /// returned by [`ExchangeManager::list_exchanges`].
    ///
    /// # Errors
    ///
    /// Returns `"Exchange <name> not found"` and leaves the active exchange
    /// unchanged if no adapter is registered under `name`.
    pub fn set_active_exchange(&mut self, name: &str) -> Result<(), String> {
        if self.exchanges.contains_key(name) {
            self.active_exchange_name = name.to_string();
            Ok(())
        } else {
            Err(format!("Exchange {} not found", name))
        }
    }

    /// Returns a shared handle to the active exchange adapter.
    ///
    /// The lookup cannot fail: the active name is always a registered key
    /// (see [`ExchangeManager::set_active_exchange`]).
    pub fn get_active_exchange(&self) -> Arc<Mutex<dyn Exchange>> {
        self.exchanges
            .get(&self.active_exchange_name)
            .expect("active exchange is always registered")
            .clone()
    }

    /// Returns the name of the active exchange.
    pub fn get_active_name(&self) -> String {
        self.active_exchange_name.clone()
    }

    /// Returns a snapshot of the registry, mapping each exchange name to its
    /// shared handle.
    ///
    /// Only the `Arc` handles are cloned, so the adapters themselves are shared
    /// with the manager rather than copied.
    pub fn get_all_exchanges(&self) -> HashMap<String, Arc<Mutex<dyn Exchange>>> {
        self.exchanges.clone()
    }

    /// Connect all exchanges that have stored credentials in the vault.
    ///
    /// Opens the vault at its default path with `master_key`, reads every
    /// stored integration, and calls [`Exchange::connect`] on the matching
    /// adapter with the stored API key and secret. A failure to connect one
    /// exchange is logged and does not stop the others. Note that the current
    /// adapters ignore credentials (see the [module
    /// documentation](crate::web::exchanges)).
    ///
    /// # Errors
    ///
    /// Returns an error if the vault cannot be opened or its integrations
    /// cannot be listed, for example because `master_key` is wrong.
    pub async fn connect_all_from_vault(&self, master_key: &str) -> Result<(), String> {
        use crate::security::integrations::{IntegrationConfig, IntegrationManager};
        use crate::security::vault::VaultManager;

        let vault_manager = VaultManager::with_default_path().map_err(|e| e.to_string())?;
        let integration_manager = IntegrationManager::new(vault_manager);

        let integrations = integration_manager.list_integrations(master_key)?;

        for integration in integrations {
            let exchange_name = match &integration.config {
                IntegrationConfig::Binance(_) => "Binance",
                IntegrationConfig::Kraken(_) => "Kraken",
                IntegrationConfig::Deribit(_) => "Deribit",
                IntegrationConfig::Polymarket(_) => "Polymarket",
            };

            if let Some(exchange_mutex) = self.exchanges.get(exchange_name) {
                let mut exchange = exchange_mutex.lock().await;

                let (key, secret) = match &integration.config {
                    IntegrationConfig::Polymarket(c) => {
                        (Some(c.api_key.clone()), Some(c.secret.clone()))
                    }
                    IntegrationConfig::Binance(c) => {
                        (Some(c.api_key.clone()), Some(c.secret.clone()))
                    }
                    IntegrationConfig::Kraken(c) => {
                        (Some(c.api_key.clone()), Some(c.secret.clone()))
                    }
                    IntegrationConfig::Deribit(c) => {
                        (Some(c.api_key.clone()), Some(c.secret.clone()))
                    }
                };

                if let Err(e) = exchange.connect(key, secret).await {
                    tracing::error!("Failed to connect exchange {}: {}", exchange_name, e);
                } else {
                    tracing::info!(
                        "Successfully connected {} using vaulted credentials",
                        exchange_name
                    );
                }
            }
        }

        Ok(())
    }
}

impl Default for ExchangeManager {
    fn default() -> Self {
        Self::new()
    }
}
