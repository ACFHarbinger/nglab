//! Universal Protobuf schema (`nglab.v1`) and the loopback frame codec.
//!
//! The message types are generated at build time from `proto/nglab/v1/*.proto`
//! by `build.rs` (pure-Rust `protox` + `prost-build`; no system `protoc`). They
//! live in [`v1`] and are re-exported here, so `nglab::pb::Frame` and
//! `nglab::pb::v1::Frame` are the same type. Oneof payloads are in
//! `nglab::pb::frame::Payload`; enum fields are stored as `i32` (use
//! `Side::try_from(order.side)` or the generated `order.side()` accessor).
//!
//! The helpers below implement the Go -> Rust loopback wire format defined in
//! `docs/adr/0013-polyglot-ipc-contracts.md`: every frame is a 4-byte
//! big-endian `u32` length followed by a serialized [`Frame`] of at most
//! [`MAX_FRAME_LEN`] bytes.
//!
//! ```
//! use nglab::pb::{decode_frame, encode_frame, frame::Payload, Frame, Heartbeat};
//!
//! let hb = Heartbeat { daemon: "crypto-daemon".into(), version: "0.1.0".into(), seq: 1, ts_nanos: 0 };
//! let frame = Frame { payload: Some(Payload::Heartbeat(hb)) };
//! let wire = encode_frame(&frame).unwrap();
//! let (decoded, used) = decode_frame(&wire).unwrap().unwrap();
//! assert_eq!(decoded, frame);
//! assert_eq!(used, wire.len());
//! ```

use prost::Message;

/// Generated types for the `nglab.v1` Protobuf package. Field and message
/// documentation lives in the `.proto` files under `proto/nglab/v1/`.
#[allow(missing_docs, clippy::all, clippy::pedantic)]
pub mod v1 {
    include!(concat!(env!("OUT_DIR"), "/nglab.v1.rs"));
}

pub use v1::*;

/// Length of the big-endian `u32` prefix in front of every loopback frame.
pub const FRAME_LEN_PREFIX: usize = 4;

/// Largest serialized [`Frame`] accepted on the loopback bridge (4 MiB).
/// Readers must reject a larger length prefix without reading the body.
pub const MAX_FRAME_LEN: usize = 4 * 1024 * 1024;

/// Errors produced by the loopback frame codec.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    /// The length prefix (or an outgoing frame) exceeds [`MAX_FRAME_LEN`].
    #[error("frame length {0} exceeds the {MAX_FRAME_LEN}-byte limit")]
    TooLarge(usize),
    /// The frame body is not a valid serialized `nglab.v1.Frame`.
    #[error("invalid nglab.v1.Frame: {0}")]
    Decode(#[from] prost::DecodeError),
}

/// Encodes `frame` as one loopback wire frame: 4-byte big-endian length + body.
///
/// # Errors
/// [`FrameError::TooLarge`] if the serialized frame exceeds [`MAX_FRAME_LEN`].
pub fn encode_frame(frame: &Frame) -> Result<Vec<u8>, FrameError> {
    let len = frame.encoded_len();
    if len > MAX_FRAME_LEN {
        return Err(FrameError::TooLarge(len));
    }
    let mut out = Vec::with_capacity(FRAME_LEN_PREFIX + len);
    // len <= MAX_FRAME_LEN < u32::MAX, so the cast is lossless.
    out.extend_from_slice(&(len as u32).to_be_bytes());
    frame.encode_raw(&mut out);
    Ok(out)
}

/// Parses a length prefix and returns the body length that follows it.
///
/// # Errors
/// [`FrameError::TooLarge`] if the announced length exceeds [`MAX_FRAME_LEN`].
pub fn frame_body_len(prefix: [u8; FRAME_LEN_PREFIX]) -> Result<usize, FrameError> {
    let len = u32::from_be_bytes(prefix) as usize;
    if len > MAX_FRAME_LEN {
        return Err(FrameError::TooLarge(len));
    }
    Ok(len)
}

/// Decodes the wire frame at the start of `buf`.
///
/// Returns `Ok(None)` when `buf` does not yet hold a complete frame (read more
/// bytes and retry), or `Ok(Some((frame, consumed)))` where `consumed` is the
/// number of bytes (prefix + body) to drop from the front of `buf`.
///
/// # Errors
/// [`FrameError::TooLarge`] for a prefix above [`MAX_FRAME_LEN`] (checked before
/// waiting for the body) and [`FrameError::Decode`] for a malformed body. Both
/// are fatal for the connection: the stream can no longer be re-synchronized.
pub fn decode_frame(buf: &[u8]) -> Result<Option<(Frame, usize)>, FrameError> {
    let Some((prefix, rest)) = buf.split_first_chunk::<FRAME_LEN_PREFIX>() else {
        return Ok(None);
    };
    let len = frame_body_len(*prefix)?;
    let Some(body) = rest.get(..len) else {
        return Ok(None);
    };
    let frame = Frame::decode(body)?;
    Ok(Some((frame, FRAME_LEN_PREFIX + len)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frames() -> Vec<Frame> {
        let hist: Vec<u64> = (0..32u64).map(|i| i * i).collect();
        let payloads = vec![
            frame::Payload::Heartbeat(Heartbeat {
                daemon: "crypto-daemon".into(),
                version: "0.1.0".into(),
                seq: 1,
                ts_nanos: 1_764_000_000_000_000_000,
            }),
            frame::Payload::Tick(Tick {
                symbol: "BTC-USDT".into(),
                venue: "binance".into(),
                bid: 97_000.5,
                ask: 97_001.25,
                bid_size: 1.5,
                ask_size: 0.75,
                last: 97_001.0,
                last_size: 0.01,
                exchange_ts_nanos: 1_764_000_000_000_000_001,
                recv_ts_nanos: 1_764_000_000_000_500_000,
                seq: 42,
            }),
            frame::Payload::BalanceUpdate(BalanceUpdate {
                venue: "binance".into(),
                asset: "USDT".into(),
                free: 1000.25,
                locked: 50.0,
                ts_nanos: 7,
            }),
            frame::Payload::Order(Order {
                id: 9,
                client_id: "c-1".into(),
                symbol: "ETH-USDT".into(),
                venue: "hft-sim".into(),
                side: Side::Sell as i32,
                order_type: OrderType::StopLimit as i32,
                time_in_force: TimeInForce::Ioc as i32,
                price: 3000.0,
                qty: 2.0,
                filled_qty: 0.5,
                status: OrderStatus::PartiallyFilled as i32,
                ts_nanos: 8,
                stop_price: 3010.0,
            }),
            frame::Payload::Position(Position {
                symbol: "ETH-USDT".into(),
                venue: "hft-sim".into(),
                qty: -0.5,
                avg_price: 3000.0,
                unrealized_pnl: -1.5,
                realized_pnl: 4.25,
                ts_nanos: 9,
            }),
            frame::Payload::HftTelemetry(HftTelemetry {
                seq: 10,
                ticks_processed: 1_000_000,
                orders_matched: 500_000,
                p50_latency_ns: 80,
                p99_latency_ns: 400,
                max_latency_ns: 12_000,
                last_write_tsc: 123_456_789,
                last_write_unix_nanos: 1_764_000_000_000_000_000,
                best_bid: 100.0,
                best_ask: 100.05,
                latency_hist: hist,
            }),
        ];
        payloads
            .into_iter()
            .map(|p| Frame { payload: Some(p) })
            .collect()
    }

    #[test]
    fn frame_round_trips_through_length_prefixed_stream() {
        let frames = sample_frames();
        let mut stream = Vec::new();
        for f in &frames {
            stream.extend(encode_frame(f).unwrap());
        }

        let mut rest = stream.as_slice();
        for want in &frames {
            let (got, used) = decode_frame(rest).unwrap().expect("complete frame");
            assert_eq!(&got, want);
            rest = &rest[used..];
        }
        assert!(rest.is_empty());
        assert!(decode_frame(rest).unwrap().is_none());
    }

    #[test]
    fn prefix_is_big_endian_body_length() {
        let frame = &sample_frames()[0];
        let wire = encode_frame(frame).unwrap();
        let body = frame.encode_to_vec();
        assert_eq!(&wire[..4], &(body.len() as u32).to_be_bytes());
        assert_eq!(&wire[4..], body.as_slice());
        let prefix: [u8; 4] = wire[..4].try_into().unwrap();
        assert_eq!(frame_body_len(prefix).unwrap(), body.len());
    }

    #[test]
    fn partial_input_asks_for_more_bytes() {
        let wire = encode_frame(&sample_frames()[1]).unwrap();
        for cut in 0..wire.len() {
            assert!(decode_frame(&wire[..cut]).unwrap().is_none(), "cut at {cut}");
        }
    }

    #[test]
    fn oversized_prefix_is_rejected_before_the_body_arrives() {
        let prefix = ((MAX_FRAME_LEN + 1) as u32).to_be_bytes();
        assert!(matches!(
            decode_frame(&prefix),
            Err(FrameError::TooLarge(n)) if n == MAX_FRAME_LEN + 1
        ));
        assert_eq!(
            frame_body_len((MAX_FRAME_LEN as u32).to_be_bytes()).unwrap(),
            MAX_FRAME_LEN
        );
    }

    #[test]
    fn oversized_frame_is_not_encoded() {
        let frame = Frame {
            payload: Some(frame::Payload::Heartbeat(Heartbeat {
                daemon: "x".repeat(MAX_FRAME_LEN),
                ..Default::default()
            })),
        };
        assert!(matches!(encode_frame(&frame), Err(FrameError::TooLarge(_))));
    }

    #[test]
    fn malformed_body_is_a_decode_error() {
        // Length 2, body = field 1 (tick) with wire type 2 claiming 9 bytes it does not have.
        let wire = [0, 0, 0, 2, 0x0a, 0x09];
        assert!(matches!(decode_frame(&wire), Err(FrameError::Decode(_))));
    }

    #[test]
    fn unknown_payload_from_a_newer_producer_decodes_as_empty() {
        // Field 15, wire type 2, zero-length: an additive payload this build does not know.
        let wire = [0, 0, 0, 2, (15 << 3) | 2, 0];
        let (frame, used) = decode_frame(&wire).unwrap().unwrap();
        assert_eq!(used, wire.len());
        assert!(frame.payload.is_none());
    }

    #[test]
    fn enum_wire_values_are_stable() {
        assert_eq!(Side::Buy as i32, 1);
        assert_eq!(Side::Sell as i32, 2);
        assert_eq!(OrderType::Limit as i32, 1);
        assert_eq!(OrderType::Market as i32, 2);
        assert_eq!(OrderType::Stop as i32, 3);
        assert_eq!(OrderType::StopLimit as i32, 4);
        assert_eq!(TimeInForce::PostOnly as i32, 5);
        assert_eq!(OrderStatus::Expired as i32, 8);
        assert_eq!(Side::try_from(2).unwrap(), Side::Sell);
        assert!(Side::try_from(3).is_err());
    }
}
