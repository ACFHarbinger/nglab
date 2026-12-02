import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { create } from "@bufbuild/protobuf";

import { DaemonStatusPanel } from "../../../components/hub/DaemonStatusPanel";
import {
  HftTelemetryPanel,
  bucketLabel,
  formatNanos,
} from "../../../components/hub/HftTelemetryPanel";
import { LiveTicksTable } from "../../../components/hub/LiveTicksTable";
import { HubTab } from "../../../components/hub/HubTab";
import type { HubSnapshot, HubTelemetry } from "../../../hooks/useHubStreams";
import { TickSchema } from "../../../pb/nglab/v1";

const mockInvoke = invoke as unknown as ReturnType<typeof vi.fn>;
const mockListen = listen as unknown as ReturnType<typeof vi.fn>;

const snapshot: HubSnapshot = {
  running: true,
  status: {
    crypto: { state: "running", pid: 4242, since: 1_764_000_000_000 },
    hft: { state: "backoff", attempt: 2, retry_in_ms: 800 },
    loopback: { state: "error", reason: "connection refused" },
    shm: null,
  },
};

const telemetry: HubTelemetry = {
  seq: 8,
  ticks_processed: 123456,
  orders_matched: 789,
  p50_latency_ns: 250,
  p99_latency_ns: 1500,
  max_latency_ns: 2_500_000,
  last_write_tsc: "1",
  last_write_unix_nanos: "1764000000000000000",
  last_write_unix_ms: 1_764_000_000_000,
  best_bid: 100.25,
  best_ask: 100.75,
  latency_hist: Array.from({ length: 32 }, (_, i) => (i >= 7 && i <= 11 ? i * 10 : 0)),
};

describe("DaemonStatusPanel", () => {
  it("shows both daemons and both links", () => {
    render(
      <DaemonStatusPanel snapshot={snapshot} busy={false} error={null} onStart={vi.fn()} onStop={vi.fn()} />,
    );
    const crypto = screen.getByTestId("hub-row-crypto-daemon");
    expect(within(crypto).getByText("running")).toBeInTheDocument();
    expect(within(crypto).getByText(/pid 4242/)).toBeInTheDocument();
    const hft = screen.getByTestId("hub-row-hft_daemon");
    expect(within(hft).getByText("backoff")).toBeInTheDocument();
    expect(within(hft).getByText("restart #2 in 800 ms")).toBeInTheDocument();
    expect(
      within(screen.getByTestId("hub-row-loopback")).getByText("connection refused"),
    ).toBeInTheDocument();
    expect(within(screen.getByTestId("hub-row-shm")).getByText("disabled")).toBeInTheDocument();
  });

  it("offers stop while running and start while stopped", () => {
    const onStart = vi.fn();
    const onStop = vi.fn();
    const { rerender } = render(
      <DaemonStatusPanel snapshot={snapshot} busy={false} error={null} onStart={onStart} onStop={onStop} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /stop hub/i }));
    expect(onStop).toHaveBeenCalledTimes(1);

    rerender(
      <DaemonStatusPanel
        snapshot={{ ...snapshot, running: false }}
        busy={false}
        error="spawn failed"
        onStart={onStart}
        onStop={onStop}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /start hub/i }));
    expect(onStart).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("alert")).toHaveTextContent("spawn failed");
  });

  it("disables the trigger while a command is in flight", () => {
    render(
      <DaemonStatusPanel snapshot={snapshot} busy={true} error={null} onStart={vi.fn()} onStop={vi.fn()} />,
    );
    expect(screen.getByRole("button", { name: /stop hub/i })).toBeDisabled();
  });
});

describe("HftTelemetryPanel", () => {
  it("waits for the first snapshot", () => {
    render(<HftTelemetryPanel telemetry={null} />);
    expect(screen.getByText(/waiting for the hft metrics block/i)).toBeInTheDocument();
  });

  it("shows counters, percentiles and the histogram", () => {
    render(<HftTelemetryPanel telemetry={telemetry} />);
    expect(screen.getByText((123456).toLocaleString())).toBeInTheDocument();
    expect(screen.getByText((789).toLocaleString())).toBeInTheDocument();
    expect(screen.getByText("250 ns")).toBeInTheDocument();
    expect(screen.getByText("1.50 µs")).toBeInTheDocument();
    expect(screen.getByText("2.50 ms")).toBeInTheDocument();
    expect(screen.getByText("100.25 / 100.75")).toBeInTheDocument();
    expect(screen.getByTestId("hft-latency-histogram")).toBeInTheDocument();
  });

  it("says so when the histogram is empty", () => {
    render(
      <HftTelemetryPanel telemetry={{ ...telemetry, latency_hist: Array.from({ length: 32 }, () => 0) }} />,
    );
    expect(screen.getByText(/no latency samples yet/i)).toBeInTheDocument();
    expect(screen.queryByTestId("hft-latency-histogram")).not.toBeInTheDocument();
  });

  it("formats durations and bucket bounds", () => {
    expect(formatNanos(999)).toBe("999 ns");
    expect(formatNanos(1_000)).toBe("1.00 µs");
    expect(formatNanos(3_000_000_000)).toBe("3.00 s");
    expect(bucketLabel(0)).toBe("1 ns");
    expect(bucketLabel(10)).toBe("1.02 µs");
  });
});

describe("LiveTicksTable", () => {
  it("shows an empty state", () => {
    render(<LiveTicksTable ticks={[]} />);
    expect(screen.getByText(/no ticks received yet/i)).toBeInTheDocument();
  });

  it("renders one row per symbol, sorted", () => {
    const ticks = [
      create(TickSchema, { symbol: "ETH-USDT", venue: "binance", bid: 3000, ask: 3000.5, seq: 7n }),
      create(TickSchema, {
        symbol: "BTC-USDT",
        venue: "binance",
        bid: 97000,
        ask: 97001,
        last: 97000.5,
        seq: 42n,
        recvTsNanos: 1_764_000_000_000_000_000n,
      }),
    ];
    render(<LiveTicksTable ticks={ticks} />);
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(within(rows[0]).getByText("BTC-USDT")).toBeInTheDocument();
    expect(within(rows[0]).getByText("97000.5000")).toBeInTheDocument();
    expect(within(rows[0]).getByText("42")).toBeInTheDocument();
    expect(within(rows[1]).getByText("ETH-USDT")).toBeInTheDocument();
    // `last` not reported in this update.
    expect(within(rows[1]).getAllByText("—").length).toBeGreaterThan(0);
  });
});

describe("HubTab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockListen.mockImplementation(() => Promise.resolve(() => {}));
    mockInvoke.mockImplementation((cmd: string) =>
      Promise.resolve(cmd === "hub_start" ? snapshot : { ...snapshot, running: false }),
    );
  });

  it("wires the start trigger to hub_start", async () => {
    render(<HubTab />);
    await waitFor(() => expect(mockInvoke).toHaveBeenCalledWith("hub_status"));
    fireEvent.click(await screen.findByRole("button", { name: /start hub/i }));
    await waitFor(() => expect(mockInvoke).toHaveBeenCalledWith("hub_start"));
    expect(await screen.findByRole("button", { name: /stop hub/i })).toBeInTheDocument();
  });
});
