//! Unified exchange interface and venue adapters.
//!
//! The [`Exchange`] trait gives the desktop app one async API for market search,
//! quotes, OHLCV history, live prices and order entry, whatever venue sits behind
//! it. [`manager::ExchangeManager`] owns one instance of every adapter, and the
//! Tauri commands talk to whichever adapter is currently selected.
//!
//! # Adapters
//!
//! | Adapter | Venue type | Symbol format | Market data | Orders |
//! | :--- | :--- | :--- | :--- | :--- |
//! | [`binance::Binance`] | Crypto spot | `BTCUSDT` | REST + WebSocket ticker | Paper simulation (always `FILLED`) |
//! | [`kraken::Kraken`] | Crypto spot | Pair key `XXBTZUSD` (REST), `XBT/USD` (WebSocket) | REST + WebSocket v1 ticker | Not supported (`Err`) |
//! | [`deribit::Deribit`] | Crypto derivatives | `BTC-PERPETUAL` | REST + JSON-RPC WebSocket ticker | Not supported (`Err`) |
//! | [`polymarket_adapter::PolymarketAdapter`] | Prediction market | Market id or slug; CLOB token id for streaming | Search and streaming only; quotes are placeholders | Not supported (`Err`) |
//!
//! Every adapter currently uses public endpoints only: [`Exchange::connect`]
//! accepts credentials but all four implementations ignore them.
//!
//! # Conventions
//!
//! - **Symbols are venue-native.** Nothing normalises `BTCUSDT`, `XBT/USD` and
//!   `BTC-PERPETUAL` into a common form. Pass back the identifiers that
//!   [`Exchange::search_markets`] returned ([`MarketSearchResult::id`] for REST
//!   calls, the values listed on [`Exchange::stream_prices`] for streaming).
//! - **Errors are boxed.** Methods return `Box<dyn Error + Send + Sync>` so
//!   transport (`reqwest`, `tokio-tungstenite`), parsing (`serde_json`,
//!   `ParseFloatError`) and venue errors can share one `?`. The Tauri layer turns
//!   them into strings.
//! - **Adapters are shared behind an async mutex.** [`Exchange::connect`] takes
//!   `&mut self`, so the manager stores each adapter as
//!   `Arc<tokio::sync::Mutex<dyn Exchange>>`. It is a `tokio` mutex because the
//!   guard is held across `.await` points.
//! - **Units.** [`CustomerCandle::time`] is in Unix seconds. Prices are in the
//!   quote currency of the symbol (a probability in `[0, 1]` for Polymarket).
//!
//! # Adding an adapter
//!
//! New crypto exchange or feed work belongs in the Go crypto daemon (`go/`), per
//! the polyglot rules in `AGENTS.md`. Only add a Rust adapter for a venue that
//! Rust owns, such as a prediction market.
//!
//! 1. Create a submodule holding a struct (usually just a `reqwest::Client`)
//!    plus private `serde` structs that mirror the venue's JSON responses.
//! 2. Implement [`Exchange`] for it with `#[async_trait::async_trait]`. Return
//!    `Err` from methods the venue does not support rather than inventing data.
//! 3. Register it in [`manager::ExchangeManager::new`] under the same string
//!    that [`Exchange::name`] returns.
//! 4. If it takes credentials, add an
//!    [`IntegrationConfig`](crate::security::integrations::IntegrationConfig)
//!    variant and map it in
//!    [`manager::ExchangeManager::connect_all_from_vault`].
//!
//! # Example
//!
//! ```rust,no_run
//! use nglab::web::exchanges::manager::ExchangeManager;
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
//! let mut manager = ExchangeManager::new();
//! manager.set_active_exchange("Binance")?;
//!
//! let exchange = manager.get_active_exchange();
//! let guard = exchange.lock().await;
//! let markets = guard.search_markets("btc", 5).await?;
//! if let Some(market) = markets.first() {
//!     let quote = guard.get_market_data(&market.id).await?;
//!     println!("{} last={} bid={} ask={}", quote.symbol, quote.price, quote.best_bid, quote.best_ask);
//! }
//! # Ok(())
//! # }
//! ```

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::error::Error;

/// Point-in-time quote for a single symbol, as returned by
/// [`Exchange::get_market_data`].
///
/// Fields that a venue's endpoint does not provide are filled with
/// approximations. Each adapter documents which ones.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketData {
    /// The symbol exactly as the caller passed it to [`Exchange::get_market_data`].
    pub symbol: String,
    /// Last traded price.
    pub price: f64,
    /// Trading volume over the last 24 hours, in base units. `0.0` when the
    /// adapter does not fetch it (Binance, Polymarket).
    pub volume: f64,
    /// Best (highest) bid price.
    pub best_bid: f64,
    /// Best (lowest) ask price.
    pub best_ask: f64,
}

/// One market returned by [`Exchange::search_markets`].
///
/// The shape is borrowed from prediction markets (outcomes and outcome tokens).
/// Spot and derivatives adapters map their instruments onto it as described on
/// each field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketSearchResult {
    /// Venue identifier to pass back into [`Exchange::get_market_data`] and
    /// [`Exchange::get_historical_candles`]: the Binance symbol, the Kraken
    /// pair key, the Deribit instrument name, or the Polymarket market id.
    pub id: String,
    /// Human-readable title: `BASE/QUOTE` for Binance, the WebSocket pair name
    /// for Kraken, the instrument name for Deribit, the event title for Polymarket.
    pub title: String,
    /// Optional longer description; the market question for Polymarket.
    pub description: Option<String>,
    /// Outcome labels for prediction markets (for example `["Yes", "No"]`);
    /// `[base, quote]` currencies for spot and derivatives venues.
    pub outcomes: Vec<String>,
    /// CLOB token ids for prediction markets, in the same order as `outcomes`;
    /// a single-element list holding the venue symbol for other venues.
    pub token_ids: Vec<String>,
    /// Total traded volume, when the venue reports it in search results.
    pub volume: Option<f64>,
    /// Current liquidity, when the venue reports it in search results.
    pub liquidity: Option<f64>,
    /// Whether the market is open for trading. Spot and derivatives adapters
    /// only return tradable instruments, so they always set `true`.
    pub active: bool,
}

/// Order ticket passed to [`Exchange::place_order`].
///
/// The string fields are free-form: adapters do not validate them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderRequest {
    /// Venue-native symbol to trade.
    pub symbol: String,
    /// Order side: `"buy"` or `"sell"`.
    pub side: String, // "buy" or "sell"
    /// Quantity in base units.
    pub quantity: f64,
    /// Limit price, or `None` for a market order.
    pub price: Option<f64>, // None for market orders
    /// Order type, for example `"limit"` or `"market"`.
    pub order_type: String, // "limit", "market", etc.
}

/// Acknowledgement returned by [`Exchange::place_order`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderResponse {
    /// Order identifier assigned by the venue (or by the paper simulator).
    pub order_id: String,
    /// Order status reported by the venue, for example `"FILLED"`.
    pub status: String,
}

/// One OHLCV candle returned by [`Exchange::get_historical_candles`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomerCandle {
    /// Start of the candle interval, as a Unix timestamp in seconds.
    pub time: u64, // Unix timestamp in seconds
    /// Opening price of the interval.
    pub open: f64,
    /// Highest traded price in the interval.
    pub high: f64,
    /// Lowest traded price in the interval.
    pub low: f64,
    /// Closing price of the interval (latest price for a candle still open).
    pub close: f64,
    /// Traded volume during the interval, in base units.
    pub volume: f64,
}

/// Live price tick delivered to the callback of [`Exchange::stream_prices`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceUpdate {
    /// Name of the source exchange, equal to its [`Exchange::name`].
    pub exchange: String,
    /// Symbol as reported by the venue's stream (Binance upper-case symbol,
    /// Kraken WebSocket pair, Deribit instrument name, Polymarket token id).
    pub symbol: String,
    /// Latest price: last trade for the crypto venues; best bid/ask midpoint
    /// (or the reported price when a side is missing) for Polymarket.
    pub price: f64,
}

/// Venue-agnostic async interface implemented by every exchange adapter.
///
/// See the [module documentation](crate::web::exchanges) for the adapter
/// matrix, symbol conventions and a checklist for adding a new venue.
/// Implementations must be `Send + Sync` because they are shared across Tauri
/// command handlers through [`manager::ExchangeManager`].
#[async_trait]
pub trait Exchange: Send + Sync {
    /// Display name of the exchange (for example `"Binance"` or `"Polymarket"`).
    ///
    /// [`manager::ExchangeManager`] registers each adapter under this name, and
    /// [`PriceUpdate::exchange`] carries it.
    fn name(&self) -> &str;

    /// Supplies optional API credentials to the adapter.
    ///
    /// No current adapter uses private endpoints, so all of them accept and
    /// ignore the credentials and return `Ok(())`. The method takes `&mut self`
    /// so that an adapter with private endpoints can store its keys.
    ///
    /// # Errors
    ///
    /// Implementations should return an error when the venue rejects the
    /// credentials.
    async fn connect(
        &mut self,
        api_key: Option<String>,
        api_secret: Option<String>,
    ) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Searches the venue's tradable markets for `query`.
    ///
    /// The crypto adapters match `query` case-insensitively as a substring of
    /// their instrument names and return at most `limit` results. Polymarket
    /// filters active events by title and applies `limit` to events, each of
    /// which can contribute several markets.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the response cannot be
    /// decoded, or the venue reports an API error.
    async fn search_markets(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MarketSearchResult>, Box<dyn Error + Send + Sync>>;

    /// Fetches the current quote for `symbol` (see [`MarketSearchResult::id`]
    /// for the expected format per venue).
    ///
    /// # Errors
    ///
    /// Returns an error if the venue does not know the symbol, the HTTP request
    /// fails, or a price cannot be parsed.
    async fn get_market_data(
        &self,
        symbol: &str,
    ) -> Result<MarketData, Box<dyn Error + Send + Sync>>;

    /// Submits an order.
    ///
    /// Only the Binance adapter accepts orders, and it simulates the fill
    /// locally (paper trading) without contacting the venue.
    ///
    /// # Errors
    ///
    /// Returns an error when the adapter does not support order placement
    /// (Kraken, Deribit, Polymarket) or the venue rejects the order.
    async fn place_order(
        &self,
        order: OrderRequest,
    ) -> Result<OrderResponse, Box<dyn Error + Send + Sync>>;

    /// Fetches recent OHLCV candles for `symbol`, oldest first.
    ///
    /// `interval` uses the common shorthand `"1m"`, `"5m"`, `"15m"`, `"30m"`,
    /// `"1h"`, `"4h"` and `"1d"`. Binance passes it through unchanged. Kraken
    /// and Deribit map it to their own resolution codes and fall back to one
    /// hour for strings they do not recognise. `limit` bounds the number of
    /// candles; each adapter documents how exactly it applies it.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the response cannot be
    /// decoded, or the venue reports an API error.
    async fn get_historical_candles(
        &self,
        symbol: &str,
        interval: &str,
        limit: usize,
    ) -> Result<Vec<CustomerCandle>, Box<dyn Error + Send + Sync>>;

    /// Streams live prices for `symbols`, calling `on_update` for every tick.
    ///
    /// The returned future runs for as long as the stream does, so callers
    /// normally spawn it on its own task. Symbol formats: Binance symbols in any
    /// case, Kraken WebSocket pair names (`XBT/USD`), Deribit instrument names,
    /// Polymarket CLOB token ids.
    ///
    /// The crypto adapters return `Ok(())` immediately for an empty symbol
    /// list. Otherwise they open one WebSocket, never reconnect, and return
    /// `Ok(())` when the socket closes or a read fails. The Polymarket adapter
    /// reconnects with backoff and never returns on its own.
    ///
    /// # Errors
    ///
    /// Returns an error if the WebSocket connection or subscription fails, or
    /// (crypto adapters) if a text frame is not valid JSON, which also ends the
    /// stream.
    async fn stream_prices(
        &self,
        symbols: Vec<String>,
        on_update: Box<dyn Fn(PriceUpdate) + Send + Sync>,
    ) -> Result<(), Box<dyn Error + Send + Sync>>;
}

pub mod binance;
pub mod deribit;
pub mod kraken;
pub mod manager;
pub mod polymarket_adapter;
