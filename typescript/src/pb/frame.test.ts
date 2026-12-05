import { create, fromBinary, toBinary } from "@bufbuild/protobuf";
import { describe, expect, it } from "vitest";

import {
  FrameSchema,
  HftTelemetrySchema,
  OrderSchema,
  OrderStatus,
  OrderType,
  Side,
  TickSchema,
  TimeInForce,
} from "./nglab/v1";

// Round-trips through the generated nglab.v1 types (proto/nglab/v1). The wire
// bytes are the same ones Go and Rust exchange (docs/adr/0013-polyglot-ipc-contracts.md).
describe("nglab.v1 Frame", () => {
  it("round-trips a tick frame, including 64-bit fields as bigint", () => {
    const tick = create(TickSchema, {
      symbol: "BTC-USDT",
      venue: "binance",
      bid: 97000.5,
      ask: 97001.25,
      exchangeTsNanos: 1_764_000_000_000_000_001n,
      seq: 42n,
    });
    const frame = create(FrameSchema, { payload: { case: "tick", value: tick } });

    const decoded = fromBinary(FrameSchema, toBinary(FrameSchema, frame));

    expect(decoded.payload.case).toBe("tick");
    if (decoded.payload.case !== "tick") return;
    expect(decoded.payload.value.symbol).toBe("BTC-USDT");
    expect(decoded.payload.value.ask).toBe(97001.25);
    expect(decoded.payload.value.exchangeTsNanos).toBe(1_764_000_000_000_000_001n);
    expect(decoded.payload.value.seq).toBe(42n);
  });

  it("round-trips an order frame with enum values", () => {
    const order = create(OrderSchema, {
      id: 9n,
      clientId: "c-1",
      side: Side.SELL,
      orderType: OrderType.STOP_LIMIT,
      timeInForce: TimeInForce.IOC,
      price: 3000,
      stopPrice: 3010,
      qty: 2,
      status: OrderStatus.PARTIALLY_FILLED,
    });
    const frame = create(FrameSchema, { payload: { case: "order", value: order } });

    const decoded = fromBinary(FrameSchema, toBinary(FrameSchema, frame));

    expect(decoded.payload.case).toBe("order");
    if (decoded.payload.case !== "order") return;
    expect(decoded.payload.value.orderType).toBe(OrderType.STOP_LIMIT);
    expect(decoded.payload.value.stopPrice).toBe(3010);
  });

  it("keeps the 32-bucket latency histogram of HFT telemetry", () => {
    const hist = Array.from({ length: 32 }, (_, i) => BigInt(i * i));
    const telemetry = create(HftTelemetrySchema, { seq: 10n, latencyHist: hist });
    const frame = create(FrameSchema, { payload: { case: "hftTelemetry", value: telemetry } });

    const decoded = fromBinary(FrameSchema, toBinary(FrameSchema, frame));

    expect(decoded.payload.case).toBe("hftTelemetry");
    if (decoded.payload.case !== "hftTelemetry") return;
    expect(decoded.payload.value.latencyHist).toEqual(hist);
  });

  it("pins the enum wire numbers mirrored by cpp/include/nglab_pod.hpp", () => {
    expect([Side.BUY, Side.SELL]).toEqual([1, 2]);
    expect([OrderType.LIMIT, OrderType.MARKET, OrderType.STOP, OrderType.STOP_LIMIT]).toEqual([
      1, 2, 3, 4,
    ]);
    expect(TimeInForce.POST_ONLY).toBe(5);
    expect(OrderStatus.EXPIRED).toBe(8);
  });

  it("decodes a payload kind from a newer producer as an unset payload", () => {
    // Field 15, wire type 2, zero length: unknown to this build.
    const decoded = fromBinary(FrameSchema, new Uint8Array([(15 << 3) | 2, 0]));
    expect(decoded.payload.case).toBeUndefined();
  });
});
