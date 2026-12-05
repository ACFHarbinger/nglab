import type { Tick } from "../../pb/nglab/v1";
import { tickKey } from "../../hooks/useHubStreams";

/** Formats a price/size field; 0 means "not reported in this update". */
function num(value: number, digits = 4): string {
  return value === 0 ? "—" : value.toFixed(digits);
}

/** Local receive time of a tick (`recv_ts_nanos`) as a wall-clock string. */
function receivedAt(tick: Tick): string {
  if (tick.recvTsNanos === 0n) return "—";
  return new Date(Number(tick.recvTsNanos / 1_000_000n)).toLocaleTimeString();
}

/** Props of {@link LiveTicksTable}. */
export interface LiveTicksTableProps {
  ticks: Tick[];
}

/** Latest tick per (venue, symbol) streamed from the Go crypto daemon via the hub. */
export function LiveTicksTable({ ticks }: LiveTicksTableProps) {
  const rows = [...ticks].sort(
    (a, b) => a.symbol.localeCompare(b.symbol) || a.venue.localeCompare(b.venue),
  );
  return (
    <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 flex flex-col gap-2 min-h-0">
      <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider">
        Live Ticks
      </h3>
      {rows.length === 0 ? (
        <p className="text-sm text-slate-600 italic">No ticks received yet.</p>
      ) : (
        <div className="overflow-auto">
          <table className="w-full text-xs font-mono">
            <thead className="text-slate-500 text-left">
              <tr>
                <th className="py-1 pr-3 font-medium">Symbol</th>
                <th className="py-1 pr-3 font-medium">Venue</th>
                <th className="py-1 pr-3 font-medium text-right">Bid</th>
                <th className="py-1 pr-3 font-medium text-right">Ask</th>
                <th className="py-1 pr-3 font-medium text-right">Last</th>
                <th className="py-1 pr-3 font-medium text-right">Seq</th>
                <th className="py-1 font-medium text-right">Received</th>
              </tr>
            </thead>
            <tbody className="text-slate-200">
              {rows.map((tick) => (
                <tr key={tickKey(tick)} className="border-t border-slate-800">
                  <td className="py-1 pr-3">{tick.symbol}</td>
                  <td className="py-1 pr-3 text-slate-400">{tick.venue}</td>
                  <td className="py-1 pr-3 text-right">{num(tick.bid)}</td>
                  <td className="py-1 pr-3 text-right">{num(tick.ask)}</td>
                  <td className="py-1 pr-3 text-right">{num(tick.last)}</td>
                  <td className="py-1 pr-3 text-right text-slate-400">{String(tick.seq)}</td>
                  <td className="py-1 text-right text-slate-400">{receivedAt(tick)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export default LiveTicksTable;
