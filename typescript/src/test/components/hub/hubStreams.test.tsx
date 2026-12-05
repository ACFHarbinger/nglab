import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { create, toBinary } from "@bufbuild/protobuf";

import {
  HUB_EVENTS,
  MAX_TICK_ROWS,
  useHubStreams,
  type HubFrameBatch,
  type HubSnapshot,
  type HubTelemetry,
} from "../../../hooks/useHubStreams";
import { FrameSchema, HeartbeatSchema, TickSchema } from "../../../pb/nglab/v1";

const mockInvoke = invoke as unknown as ReturnType<typeof vi.fn>;
const mockListen = listen as unknown as ReturnType<typeof vi.fn>;

type Handler = (event: { payload: unknown }) => void;

let handlers: Record<string, Handler>;
let unlisten: ReturnType<typeof vi.fn>;

const running: HubSnapshot = {
  running: true,
  status: {
    crypto: { state: "running", pid: 42, since: 1_764_000_000_000 },
    hft: { state: "starting" },
    loopback: { state: "connecting" },
    shm: { state: "connecting" },
  },
};

const stopped: HubSnapshot = {
  running: false,
  status: { crypto: null, hft: null, loopback: null, shm: null },
};

function tickBytes(symbol: string, seq: bigint, bid = 100): number[] {
  const tick = create(TickSchema, { symbol, venue: "binance", bid, ask: bid + 1, seq });
  return Array.from(
    toBinary(FrameSchema, create(FrameSchema, { payload: { case: "tick", value: tick } })),
  );
}

function emit(event: string, payload: unknown) {
  const handler = handlers[event];
  if (!handler) throw new Error(`no listener for ${event}`);
  act(() => handler({ payload }));
}

async function renderSubscribed() {
  const hook = renderHook(() => useHubStreams());
  await waitFor(() => expect(Object.keys(handlers)).toHaveLength(3));
  return hook;
}

describe("useHubStreams", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    handlers = {};
    unlisten = vi.fn();
    mockListen.mockImplementation((event: string, cb: Handler) => {
      handlers[event] = cb;
      return Promise.resolve(unlisten);
    });
    mockInvoke.mockImplementation((cmd: string) =>
      Promise.resolve(cmd === "hub_start" ? running : stopped),
    );
  });

  it("subscribes to the three hub events and loads the current status", async () => {
    const { result } = await renderSubscribed();
    expect(Object.keys(handlers).sort()).toEqual(
      [HUB_EVENTS.frame, HUB_EVENTS.status, HUB_EVENTS.telemetry].sort(),
    );
    expect(mockInvoke).toHaveBeenCalledWith("hub_status");
    expect(result.current.snapshot).toEqual(stopped);
    expect(result.current.telemetry).toBeNull();
    expect(result.current.ticks).toEqual([]);
  });

  it("unsubscribes on unmount", async () => {
    const { unmount } = await renderSubscribed();
    unmount();
    expect(unlisten).toHaveBeenCalledTimes(3);
  });

  it("unsubscribes listeners that resolve after unmount", async () => {
    const pending: Array<() => void> = [];
    mockListen.mockImplementation(
      () => new Promise((resolve) => pending.push(() => resolve(unlisten))),
    );
    const { unmount } = renderHook(() => useHubStreams());
    unmount();
    await act(async () => {
      pending.forEach((resolve) => resolve());
    });
    expect(unlisten).toHaveBeenCalledTimes(3);
  });

  it("starts and stops the hub via invoke", async () => {
    const { result } = await renderSubscribed();
    await act(() => result.current.start());
    expect(mockInvoke).toHaveBeenCalledWith("hub_start");
    expect(result.current.snapshot).toEqual(running);

    await act(() => result.current.stop());
    expect(mockInvoke).toHaveBeenCalledWith("hub_stop");
    expect(result.current.snapshot.running).toBe(false);
    expect(result.current.busy).toBe(false);
  });

  it("surfaces command errors", async () => {
    const { result } = await renderSubscribed();
    mockInvoke.mockRejectedValueOnce("daemon binary missing");
    await act(() => result.current.start());
    expect(result.current.error).toBe("daemon binary missing");
    expect(result.current.busy).toBe(false);
  });

  it("applies status and telemetry events", async () => {
    const { result } = await renderSubscribed();
    emit(HUB_EVENTS.status, running);
    expect(result.current.snapshot).toEqual(running);

    const telemetry: HubTelemetry = {
      seq: 2,
      ticks_processed: 10,
      orders_matched: 3,
      p50_latency_ns: 200,
      p99_latency_ns: 900,
      max_latency_ns: 4000,
      last_write_tsc: "9007199254740993",
      last_write_unix_nanos: "1764000000123456789",
      last_write_unix_ms: 1_764_000_000_123,
      best_bid: 99.5,
      best_ask: 100.5,
      latency_hist: Array.from({ length: 32 }, () => 0),
    };
    emit(HUB_EVENTS.telemetry, telemetry);
    expect(result.current.telemetry).toEqual(telemetry);
  });

  it("decodes protobuf frames and keeps the latest tick per symbol", async () => {
    const { result } = await renderSubscribed();
    const heartbeat = create(HeartbeatSchema, { daemon: "crypto-daemon", version: "0.1.0", seq: 3n });
    const batch: HubFrameBatch = {
      frames: [
        tickBytes("BTC-USDT", 1n),
        tickBytes("ETH-USDT", 1n),
        Array.from(
          toBinary(
            FrameSchema,
            create(FrameSchema, { payload: { case: "heartbeat", value: heartbeat } }),
          ),
        ),
        [(15 << 3) | 2, 0], // payload kind from a newer producer
        [0xff, 0xff, 0xff], // malformed
      ],
      received: 9,
      dropped: 1,
    };
    emit(HUB_EVENTS.frame, batch);
    emit(HUB_EVENTS.frame, { frames: [tickBytes("BTC-USDT", 2n, 200)], received: 1, dropped: 0 });

    const { ticks, heartbeats, frameStats } = result.current;
    expect(ticks.map((t) => [t.symbol, t.seq, t.bid])).toEqual([
      ["ETH-USDT", 1n, 100],
      ["BTC-USDT", 2n, 200],
    ]);
    expect(heartbeats.map((h) => [h.daemon, h.seq])).toEqual([["crypto-daemon", 3n]]);
    expect(frameStats).toEqual({ received: 10, dropped: 1, decodeErrors: 1, unknown: 1 });
  });

  it("bounds the tick buffer, evicting the least recently updated rows", async () => {
    const { result } = await renderSubscribed();
    const frames = Array.from({ length: MAX_TICK_ROWS + 5 }, (_, i) => tickBytes(`S${i}`, 1n));
    emit(HUB_EVENTS.frame, { frames, received: frames.length, dropped: 0 });
    expect(result.current.ticks).toHaveLength(MAX_TICK_ROWS);
    expect(result.current.ticks[0].symbol).toBe("S5");
  });
});
