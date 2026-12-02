import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { fromBinary } from "@bufbuild/protobuf";

import { FrameSchema, type Heartbeat, type Tick } from "../pb/nglab/v1";

/*
 * Thin consumer of the Rust daemon hub (typescript/src-tauri/src/commands/hub.rs).
 *
 * Commands: `hub_start`, `hub_stop`, `hub_status` (each returns a HubSnapshot).
 * Events:
 *   - `hub://status`    HubSnapshot, on every change (plus a final `running: false`).
 *   - `hub://telemetry` HubTelemetry, at most 4 Hz.
 *   - `hub://frame`     HubFrameBatch, at most 10 Hz. Each entry of `frames` is one
 *                       serialized `nglab.v1.Frame` as a byte array (number[]),
 *                       decoded here with the generated @bufbuild/protobuf types.
 */

/** Event names emitted by the Rust hub forwarders. */
export const HUB_EVENTS = {
  status: "hub://status",
  telemetry: "hub://telemetry",
  frame: "hub://frame",
} as const;

/** Mirrors `nglab::hub::DaemonStatus` (serde internally tagged on `state`). */
export type DaemonStatus =
  | { state: "stopped" }
  | { state: "starting" }
  | { state: "running"; pid: number; since: number }
  | { state: "backoff"; attempt: number; retry_in_ms: number }
  | { state: "failed"; reason: string };

/** Mirrors `nglab::hub::LinkStatus`. */
export type LinkStatus =
  | { state: "connecting" }
  | { state: "connected" }
  | { state: "stale" }
  | { state: "error"; reason: string }
  | { state: "closed" };

/** Mirrors `nglab::hub::HubStatus`; `null` marks a component that is not enabled. */
export interface HubStatus {
  crypto: DaemonStatus | null;
  hft: DaemonStatus | null;
  loopback: LinkStatus | null;
  shm: LinkStatus | null;
}

/** Payload of the hub commands and of `hub://status`. */
export interface HubSnapshot {
  running: boolean;
  status: HubStatus;
}

/**
 * Payload of `hub://telemetry`: one snapshot of the C++ HFT MetricsBlock.
 * Values above 2^53 (raw TSC, ns wall clock) arrive as decimal strings.
 */
export interface HubTelemetry {
  seq: number;
  ticks_processed: number;
  orders_matched: number;
  p50_latency_ns: number;
  p99_latency_ns: number;
  max_latency_ns: number;
  last_write_tsc: string;
  last_write_unix_nanos: string;
  last_write_unix_ms: number;
  best_bid: number;
  best_ask: number;
  /** 32 buckets; bucket i counts latencies in [2^i, 2^(i+1)) ns. */
  latency_hist: number[];
}

/** Payload of `hub://frame`. */
export interface HubFrameBatch {
  /** Serialized `nglab.v1.Frame` messages (no length prefix), one byte array each. */
  frames: number[][];
  /** Frames the hub received since the previous batch (before coalescing). */
  received: number;
  /** Frames lost since the previous batch (lag or overflow in the forwarder). */
  dropped: number;
}

/** Frame counters for display. */
export interface HubFrameStats {
  /** Frames received by the hub (sum of `HubFrameBatch.received`). */
  received: number;
  /** Frames the forwarder reported as dropped. */
  dropped: number;
  /** Frame payloads this UI could not decode. */
  decodeErrors: number;
  /** Frames with a payload kind this build does not know (newer producer). */
  unknown: number;
}

/** Most (venue, symbol) rows kept in the live ticks buffer. */
export const MAX_TICK_ROWS = 256;
/** Most daemons whose last heartbeat is kept. */
export const MAX_HEARTBEATS = 16;

const EMPTY_SNAPSHOT: HubSnapshot = {
  running: false,
  status: { crypto: null, hft: null, loopback: null, shm: null },
};

const EMPTY_STATS: HubFrameStats = { received: 0, dropped: 0, decodeErrors: 0, unknown: 0 };

/** Key of a tick row in the live ticks buffer. */
export const tickKey = (tick: Pick<Tick, "venue" | "symbol">): string =>
  `${tick.venue}|${tick.symbol}`;

/**
 * Replaces `key` in a bounded, recency-ordered map: the updated entry moves to
 * the end and the least recently updated entries are evicted past `cap`.
 */
function putBounded<V>(map: Map<string, V>, key: string, value: V, cap: number): void {
  map.delete(key);
  map.set(key, value);
  while (map.size > cap) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** State and triggers returned by {@link useHubStreams}. */
export interface HubStreams {
  snapshot: HubSnapshot;
  telemetry: HubTelemetry | null;
  /** Latest tick per (venue, symbol), least recently updated first; bounded by MAX_TICK_ROWS. */
  ticks: Tick[];
  /** Latest heartbeat per daemon. */
  heartbeats: Heartbeat[];
  frameStats: HubFrameStats;
  /** A start/stop/status call is in flight. */
  busy: boolean;
  /** Last command or subscription error, if any. */
  error: string | null;
  start: () => Promise<void>;
  stop: () => Promise<void>;
  refresh: () => Promise<void>;
}

/**
 * Subscribes to the hub's `hub://status`, `hub://telemetry` and `hub://frame`
 * events for the lifetime of the component and exposes start/stop triggers.
 * Display state only: frames are decoded and the latest one per key is kept.
 */
export function useHubStreams(): HubStreams {
  const [snapshot, setSnapshot] = useState<HubSnapshot>(EMPTY_SNAPSHOT);
  const [telemetry, setTelemetry] = useState<HubTelemetry | null>(null);
  const [tickMap, setTickMap] = useState<Map<string, Tick>>(() => new Map());
  const [heartbeatMap, setHeartbeatMap] = useState<Map<string, Heartbeat>>(() => new Map());
  const [frameStats, setFrameStats] = useState<HubFrameStats>(EMPTY_STATS);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onFrames = useCallback((batch: HubFrameBatch) => {
    const ticks: Tick[] = [];
    const heartbeats: Heartbeat[] = [];
    let decodeErrors = 0;
    let unknown = 0;
    for (const bytes of batch.frames) {
      try {
        const frame = fromBinary(FrameSchema, Uint8Array.from(bytes));
        switch (frame.payload.case) {
          case "tick":
            ticks.push(frame.payload.value);
            break;
          case "heartbeat":
            heartbeats.push(frame.payload.value);
            break;
          case undefined:
            unknown += 1;
            break;
          default:
            // Orders, positions, balances and telemetry frames are not shown
            // by the hub panels yet.
            break;
        }
      } catch {
        decodeErrors += 1;
      }
    }
    if (ticks.length > 0) {
      setTickMap((prev) => {
        const next = new Map(prev);
        for (const tick of ticks) putBounded(next, tickKey(tick), tick, MAX_TICK_ROWS);
        return next;
      });
    }
    if (heartbeats.length > 0) {
      setHeartbeatMap((prev) => {
        const next = new Map(prev);
        for (const hb of heartbeats) putBounded(next, hb.daemon, hb, MAX_HEARTBEATS);
        return next;
      });
    }
    setFrameStats((prev) => ({
      received: prev.received + batch.received,
      dropped: prev.dropped + batch.dropped,
      decodeErrors: prev.decodeErrors + decodeErrors,
      unknown: prev.unknown + unknown,
    }));
  }, []);

  useEffect(() => {
    let disposed = false;
    const unlisteners: UnlistenFn[] = [];

    const subscribe = async <T>(event: string, handler: (payload: T) => void) => {
      const unlisten = await listen<T>(event, (e) => handler(e.payload));
      // The component may have unmounted while `listen` was pending.
      if (disposed) unlisten();
      else unlisteners.push(unlisten);
    };

    Promise.all([
      subscribe<HubSnapshot>(HUB_EVENTS.status, setSnapshot),
      subscribe<HubTelemetry>(HUB_EVENTS.telemetry, setTelemetry),
      subscribe<HubFrameBatch>(HUB_EVENTS.frame, onFrames),
    ]).catch((err) => {
      if (!disposed) setError(`Failed to subscribe to hub events: ${errorMessage(err)}`);
    });

    invoke<HubSnapshot>("hub_status")
      .then((current) => {
        if (!disposed && current) setSnapshot(current);
      })
      .catch((err) => {
        if (!disposed) setError(errorMessage(err));
      });

    return () => {
      disposed = true;
      for (const unlisten of unlisteners) unlisten();
      unlisteners.length = 0;
    };
  }, [onFrames]);

  const run = useCallback(async (command: "hub_start" | "hub_stop" | "hub_status") => {
    setBusy(true);
    setError(null);
    try {
      const next = await invoke<HubSnapshot>(command);
      if (next) setSnapshot(next);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, []);

  const start = useCallback(() => run("hub_start"), [run]);
  const stop = useCallback(() => run("hub_stop"), [run]);
  const refresh = useCallback(() => run("hub_status"), [run]);

  return {
    snapshot,
    telemetry,
    ticks: Array.from(tickMap.values()),
    heartbeats: Array.from(heartbeatMap.values()),
    frameStats,
    busy,
    error,
    start,
    stop,
    refresh,
  };
}
