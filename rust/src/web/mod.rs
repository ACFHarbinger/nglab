/*!
 * Web scrapers and real-time data streaming.
 *
 * Implements WebSocket clients for live price feeds and HTTP scrapers
 * for historical data ingestion from platforms like Polymarket.
 *
 * - [`exchanges`]: the venue-agnostic [`exchanges::Exchange`] trait, its
 *   Binance, Kraken, Deribit and Polymarket adapters, and the registry the
 *   desktop app uses to switch between them.
 * - [`polymarket`]: Polymarket gamma/CLOB REST scraper (market resolution,
 *   search, price history export to CSV).
 * - [`scraper`]: the [`scraper::WebScraper`] trait for CSV downloaders.
 * - [`streaming`]: Polymarket CLOB WebSocket price stream with reconnection.
 */

pub mod exchanges;
pub mod polymarket;
pub mod scraper;
pub mod streaming;
