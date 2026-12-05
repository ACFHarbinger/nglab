import { useHubStreams } from "../../hooks/useHubStreams";
import { DaemonStatusPanel } from "./DaemonStatusPanel";
import { HftTelemetryPanel } from "./HftTelemetryPanel";
import { LiveTicksTable } from "./LiveTicksTable";

/**
 * "Hub" tab: daemon lifecycle, HFT telemetry and live ticks from the Rust
 * daemon hub. Pure display + start/stop triggers.
 */
export function HubTab() {
  const { snapshot, telemetry, ticks, heartbeats, frameStats, busy, error, start, stop } =
    useHubStreams();
  return (
    <div className="grid grid-cols-12 gap-4 h-full p-4 overflow-auto">
      <div className="col-span-12 lg:col-span-4 flex flex-col gap-4">
        <DaemonStatusPanel
          snapshot={snapshot}
          busy={busy}
          error={error}
          onStart={() => void start()}
          onStop={() => void stop()}
        />
        <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 text-xs text-slate-400 font-mono space-y-1">
          <p>
            frames received {frameStats.received} · dropped {frameStats.dropped} · undecodable{" "}
            {frameStats.decodeErrors} · unknown kind {frameStats.unknown}
          </p>
          {heartbeats.map((hb) => (
            <p key={hb.daemon}>
              heartbeat {hb.daemon} v{hb.version} #{String(hb.seq)}
            </p>
          ))}
        </section>
      </div>
      <div className="col-span-12 lg:col-span-8 flex flex-col gap-4">
        <HftTelemetryPanel telemetry={telemetry} />
        <LiveTicksTable ticks={ticks} />
      </div>
    </div>
  );
}

export default HubTab;
