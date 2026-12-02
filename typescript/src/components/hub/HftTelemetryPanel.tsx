import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { HubTelemetry } from "../../hooks/useHubStreams";

/** Formats a nanosecond duration with a readable unit. */
export function formatNanos(ns: number): string {
  if (ns < 1_000) return `${ns} ns`;
  if (ns < 1_000_000) return `${(ns / 1_000).toFixed(2)} µs`;
  if (ns < 1_000_000_000) return `${(ns / 1_000_000).toFixed(2)} ms`;
  return `${(ns / 1_000_000_000).toFixed(2)} s`;
}

/** Label of histogram bucket `i`: its lower bound, 2^i ns. */
export function bucketLabel(i: number): string {
  return formatNanos(2 ** i);
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-slate-950/50 border border-slate-800 rounded-lg px-3 py-2">
      <p className="text-[10px] uppercase tracking-wider text-slate-500">{label}</p>
      <p className="text-lg font-mono text-slate-100">{value}</p>
    </div>
  );
}

/** Props of {@link HftTelemetryPanel}. */
export interface HftTelemetryPanelProps {
  telemetry: HubTelemetry | null;
}

/**
 * Counters, latency percentiles and the 32-bucket latency histogram from the
 * C++ HFT daemon's shared-memory metrics block, as published by the hub.
 */
export function HftTelemetryPanel({ telemetry }: HftTelemetryPanelProps) {
  if (!telemetry) {
    return (
      <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-4">
        <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider">
          HFT Telemetry
        </h3>
        <p className="text-sm text-slate-600 italic mt-3">
          Waiting for the HFT metrics block...
        </p>
      </section>
    );
  }

  const histogram = telemetry.latency_hist.map((count, i) => ({
    bucket: bucketLabel(i),
    count,
  }));
  // Trim empty buckets at both ends so the populated range fills the chart.
  const first = histogram.findIndex((b) => b.count > 0);
  const last = histogram.length - 1 - [...histogram].reverse().findIndex((b) => b.count > 0);
  const visible = first === -1 ? [] : histogram.slice(first, last + 1);

  return (
    <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 flex flex-col gap-3">
      <header className="flex items-baseline justify-between">
        <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider">
          HFT Telemetry
        </h3>
        <span className="text-xs text-slate-500 font-mono">
          seq {telemetry.seq} · {new Date(telemetry.last_write_unix_ms).toLocaleTimeString()}
        </span>
      </header>
      <div className="grid grid-cols-3 gap-2">
        <Stat label="Ticks processed" value={telemetry.ticks_processed.toLocaleString()} />
        <Stat label="Orders matched" value={telemetry.orders_matched.toLocaleString()} />
        <Stat
          label="Best bid / ask"
          value={`${telemetry.best_bid.toFixed(2)} / ${telemetry.best_ask.toFixed(2)}`}
        />
        <Stat label="p50 latency" value={formatNanos(telemetry.p50_latency_ns)} />
        <Stat label="p99 latency" value={formatNanos(telemetry.p99_latency_ns)} />
        <Stat label="Max latency" value={formatNanos(telemetry.max_latency_ns)} />
      </div>
      <div>
        <p className="text-xs text-slate-500 mb-1">Tick-to-decision latency histogram (count per bucket)</p>
        {visible.length === 0 ? (
          <p className="text-sm text-slate-600 italic">No latency samples yet.</p>
        ) : (
          <div className="h-48" data-testid="hft-latency-histogram">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={visible} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis dataKey="bucket" stroke="#64748b" fontSize={10} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={10} tickLine={false} width={48} />
                <Tooltip
                  cursor={{ fill: "#1e293b" }}
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }}
                  labelFormatter={(label) => `≥ ${label}`}
                />
                <Bar dataKey="count" name="samples" fill="#818cf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </section>
  );
}

export default HftTelemetryPanel;
