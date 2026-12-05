//! Real-time Polymarket price streaming over the CLOB market WebSocket.
//!
//! Streaming takes two steps:
//!
//! 1. [`resolve_polymarket_token_ids`] turns a market URL, slug or id into the
//!    outcome token ids to subscribe to (plus display metadata).
//! 2. [`stream_polymarket_prices_loop`] subscribes to those tokens and reports
//!    every price change, connection status change and health sample as a
//!    [`StreamEvent`] through a callback. It reconnects with exponential
//!    backoff until the caller clears its `ws_running` flag.
//!
//! The Tauri `stream_polymarket_prices` command forwards each event to the UI
//! unchanged. The Polymarket [`Exchange`](crate::web::exchanges::Exchange)
//! adapter keeps only the `Data` events.

use crate::web::polymarket::{MarketMetadata, PolymarketScraper};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};

/// Real-time price update received from the Polymarket WebSocket.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PolymarketPriceUpdate {
    /// The unique identifier for the asset/outcome token.
    pub asset_id: String,
    /// The latest mid-price calculated from the WebSocket message.
    pub price: f64,
}

/// Resolves a Polymarket market source (URL or slug) into outcome token IDs and metadata.
///
/// `market_source` can be:
///
/// - a Polymarket page URL (anything starting with `http`): the last non-empty
///   path segment is used as the slug, so a trailing `/` is tolerated;
/// - an event or market id, or an event or market slug, resolved by
///   [`PolymarketScraper::resolve_market`];
/// - `"1"` or `"test"`: a fixed, long-running live market used for manual
///   testing (it still requires network access).
///
/// Returns the CLOB token ids in outcome order, ready for
/// [`stream_polymarket_prices_loop`], together with the market title and
/// outcome names.
///
/// # Errors
///
/// Returns `"Failed to resolve market: ..."` if no event or market matches, or
/// if the Polymarket API request fails.
pub async fn resolve_polymarket_token_ids(
    market_source: &str,
) -> Result<(Vec<String>, MarketMetadata), String> {
    let mut scraper = PolymarketScraper::new();

    // Handle Test/Mock cases
    if market_source == "1" || market_source == "test" {
        // Use a stable, high-volume market for testing (Warsh)
        let target_slug = "will-trump-nominate-kevin-warsh-as-the-next-fed-chair";
        scraper
            .resolve_market(target_slug)
            .await
            .map_err(|e| format!("Failed to resolve market: {}", e))?;
    } else {
        let mut target_id = market_source.to_string();

        if target_id.starts_with("http") {
            if let Ok(url) = url::Url::parse(&target_id) {
                if let Some(segments) = url.path_segments() {
                    let segments_vec: Vec<&str> = segments.collect();
                    if let Some(last) = segments_vec.last() {
                        if !last.is_empty() {
                            target_id = last.to_string();
                        } else if segments_vec.len() > 1 {
                            target_id = segments_vec[segments_vec.len() - 2].to_string();
                        }
                    }
                }
            }
        }

        scraper
            .resolve_market(&target_id)
            .await
            .map_err(|e| format!("Failed to resolve market: {}", e))?;
    }

    let metadata = scraper.get_metadata();
    let token_ids = metadata.outcomes.iter().map(|o| o.id.clone()).collect();
    Ok((token_ids, metadata))
}

/// Events emitted by the streaming loop.
///
/// Serialised as internally tagged JSON, with the variant name in snake case
/// under `type`, for example
/// `{"type":"data","asset_id":"123","price":0.42}`.
#[derive(Serialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// New price update
    Data {
        /// CLOB token id of the outcome whose price changed.
        asset_id: String,
        /// Midpoint of the best bid and best ask, or the reported `price` when
        /// either side is missing from the message.
        price: f64,
    },
    /// Periodic health/latency update
    Health {
        /// Milliseconds since the last WebSocket pong, sampled every 5 s just
        /// after sending a ping. This is an approximation, not a round-trip
        /// time; samples above 5000 ms (a missed pong) are reported as `0`.
        latency_ms: u64,
        /// Text messages received per second over the last 5 s sampling window.
        msgs_per_sec: f64,
    },
    /// Status transition (connecting, connected, retrying)
    Status {
        /// Machine-readable state: `"connecting"`, `"connected"` or `"retrying"`.
        status: String,
        /// Human-readable description for display.
        message: String,
    },
}

/// Runs the background loop for streaming prices from Polymarket with reconnection support.
///
/// Subscribes to `token_ids` on the Polymarket CLOB market WebSocket and calls
/// `on_event` for every [`StreamEvent`]. The future completes only once
/// `ws_running` is set to `false`, so callers spawn it on its own task and
/// clear the flag to stop it. The flag is checked between messages and before
/// each reconnect, so a stop takes effect after the next message or ping reply
/// (normally within about 5 s). A stop that arrives during a backoff sleep takes
/// effect after the sleep and one more connection attempt.
///
/// Only `price_change` messages produce [`StreamEvent::Data`]; other market
/// channel messages, such as order-book snapshots, are ignored.
///
/// Connection failures are never returned. They are reported as `retrying`
/// [`StreamEvent::Status`] events, followed by a reconnect after an exponential
/// backoff of 1, 2, 4, 8 and 16 s, then 30 s per attempt.
pub async fn stream_polymarket_prices_loop<F>(
    token_ids: Vec<String>,
    ws_running: Arc<AtomicBool>,
    on_event: F,
) where
    F: Fn(StreamEvent) + Send + Sync + 'static,
{
    let url = "wss://ws-subscriptions-clob.polymarket.com/ws/market";
    // Number of consecutive failed attempts (handshake errors or dropped
    // connections). It drives the backoff below and is reset by every
    // successful handshake.
    let mut retry_count = 0;
    // Ceiling for the delay between attempts, so that after a long outage the
    // stream recovers within 30 s of the endpoint coming back.
    let max_backoff = 30; // seconds
    // Shared with each connection's health task, which reports through the
    // same callback.
    let shared_on_event = Arc::new(on_event);

    while ws_running.load(Ordering::SeqCst) {
        if retry_count > 0 {
            // Exponential backoff: the first attempt connects immediately, and
            // retries then wait 1, 2, 4, 8 and 16 s, then 30 s each. Short
            // early delays recover quickly from a brief network blip; doubling
            // stops a real outage from turning into a tight reconnect loop
            // against Polymarket's endpoint.
            //
            // Only the delay is capped, not `retry_count`: `2u64.pow` overflows
            // once 65 consecutive attempts have failed (about 30 minutes).
            let backoff = (2u64.pow(retry_count - 1)).min(max_backoff);
            // Tell the UI why prices stopped before going quiet for the delay.
            (shared_on_event)(StreamEvent::Status {
                status: "retrying".to_string(),
                message: format!("Connection lost. Retrying in {}s...", backoff),
            });
            tokio::time::sleep(tokio::time::Duration::from_secs(backoff)).await;
        }

        (shared_on_event)(StreamEvent::Status {
            status: "connecting".to_string(),
            message: "Connecting to Polymarket...".to_string(),
        });

        match connect_async(url).await {
            Ok((ws_stream, _)) => {
                eprintln!("✅ Connected to Polymarket WebSocket");
                (shared_on_event)(StreamEvent::Status {
                    status: "connected".to_string(),
                    message: "Streaming active".to_string(),
                });
                // Reset on a successful handshake, so when this connection
                // later drops the first retry waits only 1 s instead of
                // inheriting the delay reached during an earlier outage.
                retry_count = 0;

                let (mut write, mut read) = ws_stream.split();
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Message>(32);
                let sender_running = ws_running.clone();

                // Health/Latency state
                let last_pong = Arc::new(tokio::sync::Mutex::new(std::time::Instant::now()));
                let msg_count = Arc::new(std::sync::atomic::AtomicU64::new(0));

                // Sender Task
                //
                // One task owns the write half and drains a channel, so both the
                // subscription below and the health task's pings can write
                // without sharing the sink. It exits when a write fails (the
                // connection is gone), or after its next message once
                // `ws_running` has been cleared.
                tokio::spawn(async move {
                    while sender_running.load(Ordering::SeqCst) {
                        if let Some(msg) = rx.recv().await {
                            if let Err(e) = write.send(msg).await {
                                eprintln!("❌ WS Send Error: {}", e);
                                break;
                            }
                        }
                    }
                });

                // 1. Subscribe
                let subscribe_msg = serde_json::json!({
                    "type": "market",
                    "assets_ids": token_ids,
                });
                let _ = tx
                    .send(Message::Text(subscribe_msg.to_string().into()))
                    .await;

                // 2. Health Monitor Task
                //
                // Every 5 s it sends a WebSocket ping and reports a health
                // sample. The ping keeps an idle connection alive, and its pong
                // wakes the listen loop below, which is how a stop request is
                // noticed on a quiet market. The task outlives its connection
                // until a ping can no longer be queued (the sender task has
                // exited), so after a reconnect the old and new health tasks can
                // both report for a few seconds.
                let health_tx = tx.clone();
                let health_running = ws_running.clone();
                let health_pong = last_pong.clone();
                let health_count = msg_count.clone();
                let health_on_event = shared_on_event.clone();

                tokio::spawn(async move {
                    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(5));
                    while health_running.load(Ordering::SeqCst) {
                        interval.tick().await;

                        // Send PING
                        if (health_tx.send(Message::Ping(Vec::new().into())).await).is_err() {
                            break;
                        }

                        // Calculate and Emit Health
                        let count = health_count.swap(0, Ordering::SeqCst);
                        // Time since the previous pong, read right after
                        // queueing this ping. While pongs keep arriving this is
                        // roughly the 5 s interval minus the round trip, not the
                        // round trip itself. Over 5 s means a pong was missed,
                        // which is reported as 0.
                        let latency = health_pong.lock().await.elapsed().as_millis() as u64;

                        (health_on_event)(StreamEvent::Health {
                            latency_ms: if latency > 5000 { 0 } else { latency },
                            msgs_per_sec: count as f64 / 5.0,
                        });
                    }
                });

                // 3. Listen loop
                //
                // `ws_running` is only checked between messages, because
                // `read.next()` is not interrupted by a stop. Market traffic or
                // the pong answering the health task's next ping wakes it up.
                let loop_on_event = shared_on_event.clone();
                while ws_running.load(Ordering::SeqCst) {
                    match read.next().await {
                        Some(Ok(msg)) => {
                            match msg {
                                Message::Text(text) => {
                                    msg_count.fetch_add(1, Ordering::SeqCst);
                                    if let Ok(value) =
                                        serde_json::from_str::<serde_json::Value>(&text)
                                    {
                                        let mut handled = false;
                                        if let Some("price_change") =
                                            value.get("event_type").and_then(|v| v.as_str())
                                        {
                                            if let Some(price_changes) = value
                                                .get("price_changes")
                                                .and_then(|v| v.as_array())
                                            {
                                                for change in price_changes {
                                                    let bid =
                                                        parse_price_value(change.get("best_bid"));
                                                    let ask =
                                                        parse_price_value(change.get("best_ask"));
                                                    let price_raw =
                                                        parse_price_value(change.get("price"));
                                                    // Prefer the bid/ask midpoint: `price`
                                                    // is the book level whose size changed,
                                                    // which can sit far from the top of book.
                                                    let price = match (bid, ask) {
                                                        (Some(b), Some(a)) => Some((b + a) / 2.0),
                                                        _ => price_raw,
                                                    };
                                                    if let (Some(p), Some(asset_id)) = (
                                                        price,
                                                        change
                                                            .get("asset_id")
                                                            .and_then(|v| v.as_str()),
                                                    ) {
                                                        (loop_on_event)(StreamEvent::Data {
                                                            asset_id: asset_id.to_string(),
                                                            price: p,
                                                        });
                                                        handled = true;
                                                    }
                                                }
                                            }
                                        }
                                        if !handled && text != "[]" && text != "PONG" {
                                            // Other message types (such as order-book
                                            // snapshots) produce no event.
                                        }
                                    }
                                }
                                Message::Pong(_) => {
                                    *last_pong.lock().await = std::time::Instant::now();
                                }
                                Message::Close(_) => break,
                                _ => {}
                            }
                        }
                        _ => break, // Connection dropped
                    }
                }

                // If we reach here, connection was lost or closed
                //
                // Check the flag before counting a retry, so a user stop exits
                // quietly instead of emitting a "retrying" status.
                if !ws_running.load(Ordering::SeqCst) {
                    break;
                }
                retry_count += 1;
            }
            Err(e) => {
                // Handshake failed (DNS, TCP, TLS or HTTP upgrade). Count it so
                // the next pass backs off before trying again.
                eprintln!("❌ Connection error: {}", e);
                retry_count += 1;
            }
        }
    }
}

/// Reads a price that Polymarket may send either as a JSON string (`"0.42"`)
/// or as a number. Returns `None` when the field is absent or unparsable.
fn parse_price_value(val: Option<&serde_json::Value>) -> Option<f64> {
    val.and_then(|v| {
        if let Some(s) = v.as_str() {
            s.parse::<f64>().ok()
        } else {
            v.as_f64()
        }
    })
}
