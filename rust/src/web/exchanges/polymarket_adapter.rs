//! Polymarket adapter: exposes the prediction-market scraper and CLOB price
//! stream through the generic [`Exchange`] trait.
//!
//! Only search and streaming return live data:
//!
//! | Method | Backed by | Notes |
//! | :--- | :--- | :--- |
//! | `search_markets` | [`PolymarketScraper::search_markets`] | Active events whose title contains the query; one result per tradable market, with CLOB token ids in `token_ids`. |
//! | `get_market_data` | [`PolymarketScraper::resolve_market`] | Only checks that the market id or slug exists. The quote is a fixed placeholder (`0.5`, bid `0.49`, ask `0.51`, volume `0.0`), not a live price. |
//! | `get_historical_candles` | none | Returns `Ok` with an empty list. |
//! | `stream_prices` | [`stream_polymarket_prices_loop`] | Takes CLOB token ids and forwards `Data` events as [`PriceUpdate`]s. Reconnects with backoff and never returns. |
//! | `place_order` | none | Not supported; always returns `Err` (needs Polymarket wallet integration). |
//!
//! `connect` is a no-op because every call above uses public endpoints.
//!
//! [`PriceUpdate`]: super::PriceUpdate
//! [`stream_polymarket_prices_loop`]: crate::web::streaming::stream_polymarket_prices_loop

use super::{
    CustomerCandle, Exchange, MarketData, MarketSearchResult, OrderRequest, OrderResponse,
};
use crate::web::polymarket::PolymarketScraper;
use async_trait::async_trait;
use std::error::Error;

/// [`Exchange`] adapter for Polymarket prediction markets.
///
/// See the [module documentation](crate::web::exchanges::polymarket_adapter)
/// for which methods return live data and which return placeholders.
pub struct PolymarketAdapter {
    scraper: PolymarketScraper,
}

impl PolymarketAdapter {
    /// Creates an adapter backed by a fresh [`PolymarketScraper`]. Performs no
    /// network I/O.
    pub fn new() -> Self {
        Self {
            scraper: PolymarketScraper::new(),
        }
    }
}

impl Default for PolymarketAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Exchange for PolymarketAdapter {
    fn name(&self) -> &str {
        "Polymarket"
    }

    async fn connect(
        &mut self,
        _api_key: Option<String>,
        _api_secret: Option<String>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        // Polymarket uses public API for most things, or clob-client for trading.
        // For now, we assume public access through the scraper.
        Ok(())
    }

    async fn search_markets(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MarketSearchResult>, Box<dyn Error + Send + Sync>> {
        let results = self.scraper.search_markets(query, limit).await?;

        Ok(results
            .into_iter()
            .map(|r| MarketSearchResult {
                id: r.id,
                title: r.title,
                description: Some(r.question),
                outcomes: r.outcomes,
                token_ids: r.clob_token_ids,
                volume: r.volume,
                liquidity: r.liquidity,
                active: r.active,
            })
            .collect())
    }

    async fn get_market_data(
        &self,
        symbol: &str,
    ) -> Result<MarketData, Box<dyn Error + Send + Sync>> {
        // A throwaway scraper is used because `resolve_market` needs `&mut self`
        // (this method only has `&self`) and appends the resolved token ids to
        // the scraper's state, which must not leak into `self.scraper`.
        //
        // Resolving is only a validation step: it turns an unknown market id or
        // slug into an `Err`. The metadata the scraper keeps (title and outcome
        // names) holds no prices, so it is not read here.
        let mut scraper = PolymarketScraper::new();
        scraper.resolve_market(symbol).await?;

        // The scraper exposes no price lookup, so this returns a fixed
        // placeholder quote. Live prices come from `stream_prices`.
        Ok(MarketData {
            symbol: symbol.to_string(),
            price: 0.5, // Placeholder
            volume: 0.0,
            best_bid: 0.49,
            best_ask: 0.51,
        })
    }

    async fn place_order(
        &self,
        _order: OrderRequest,
    ) -> Result<OrderResponse, Box<dyn Error + Send + Sync>> {
        Err("Order placement not implemented for Polymarket adapter yet (requires Poly wallet integration)".into())
    }

    async fn get_historical_candles(
        &self,
        _symbol: &str,
        _interval: &str,
        _limit: usize,
    ) -> Result<Vec<CustomerCandle>, Box<dyn Error + Send + Sync>> {
        // PolymarketScraper handles history but returns raw items.
        // We'd need to convert them to CustomerCandle.
        Ok(Vec::new())
    }

    async fn stream_prices(
        &self,
        symbols: Vec<String>,
        on_update: Box<dyn Fn(super::PriceUpdate) + Send + Sync>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        use crate::web::streaming::stream_polymarket_prices_loop;
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        // The trait has no stop handle, so this flag is private and never
        // cleared: the loop reconnects forever and this future only ends if the
        // task running it is aborted or dropped. Only `Data` events are
        // forwarded; status and health events have no `PriceUpdate` equivalent.
        let running = Arc::new(AtomicBool::new(true));

        stream_polymarket_prices_loop(symbols, running, move |event| {
            if let crate::web::streaming::StreamEvent::Data { asset_id, price } = event {
                on_update(super::PriceUpdate {
                    exchange: "Polymarket".to_string(),
                    symbol: asset_id,
                    price,
                });
            }
        })
        .await;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_builds_without_network_io() {
        let _exchange = PolymarketAdapter::default();
    }
}
