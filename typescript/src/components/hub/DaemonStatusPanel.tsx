import clsx from "clsx";
import { Play, Square } from "lucide-react";

import type { DaemonStatus, HubSnapshot, LinkStatus } from "../../hooks/useHubStreams";

type Tone = "good" | "warn" | "bad" | "idle";

const TONE_CLASS: Record<Tone, string> = {
  good: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  warn: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  bad: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  idle: "bg-slate-800 text-slate-400 border-slate-700",
};

const TONE_DOT: Record<Tone, string> = {
  good: "bg-emerald-400",
  warn: "bg-amber-400",
  bad: "bg-rose-400",
  idle: "bg-slate-500",
};

function daemonView(status: DaemonStatus | null): { label: string; tone: Tone; detail?: string } {
  if (!status) return { label: "disabled", tone: "idle" };
  switch (status.state) {
    case "running":
      return {
        label: "running",
        tone: "good",
        detail: `pid ${status.pid} · since ${new Date(status.since).toLocaleTimeString()}`,
      };
    case "starting":
      return { label: "starting", tone: "warn" };
    case "backoff":
      return {
        label: "backoff",
        tone: "warn",
        detail: `restart #${status.attempt} in ${status.retry_in_ms} ms`,
      };
    case "failed":
      return { label: "failed", tone: "bad", detail: status.reason };
    case "stopped":
      return { label: "stopped", tone: "idle" };
  }
}

function linkView(status: LinkStatus | null): { label: string; tone: Tone; detail?: string } {
  if (!status) return { label: "disabled", tone: "idle" };
  switch (status.state) {
    case "connected":
      return { label: "connected", tone: "good" };
    case "connecting":
      return { label: "connecting", tone: "warn" };
    case "stale":
      return { label: "stale", tone: "warn" };
    case "error":
      return { label: "error", tone: "bad", detail: status.reason };
    case "closed":
      return { label: "closed", tone: "idle" };
  }
}

function StatusRow({
  name,
  role,
  view,
}: {
  name: string;
  role: string;
  view: { label: string; tone: Tone; detail?: string };
}) {
  return (
    <li className="flex items-start justify-between gap-4 py-2" data-testid={`hub-row-${name}`}>
      <div className="min-w-0">
        <p className="text-sm font-medium text-slate-200">{name}</p>
        <p className="text-xs text-slate-500">{role}</p>
        {view.detail && (
          <p className="text-xs text-slate-400 font-mono mt-0.5 break-all">{view.detail}</p>
        )}
      </div>
      <span
        className={clsx(
          "shrink-0 inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium",
          TONE_CLASS[view.tone],
        )}
      >
        <span className={clsx("w-1.5 h-1.5 rounded-full", TONE_DOT[view.tone])} />
        {view.label}
      </span>
    </li>
  );
}

/** Props of {@link DaemonStatusPanel}. */
export interface DaemonStatusPanelProps {
  snapshot: HubSnapshot;
  busy: boolean;
  error: string | null;
  onStart: () => void;
  onStop: () => void;
}

/**
 * Status of both supervised daemons (Go crypto daemon, C++ HFT daemon) and
 * their IPC links, with the hub start/stop triggers.
 */
export function DaemonStatusPanel({ snapshot, busy, error, onStart, onStop }: DaemonStatusPanelProps) {
  const { running, status } = snapshot;
  return (
    <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 flex flex-col gap-3">
      <header className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider">
            Daemon Hub
          </h3>
          <p className="text-xs text-slate-500">{running ? "Hub running" : "Hub stopped"}</p>
        </div>
        {running ? (
          <button
            type="button"
            onClick={onStop}
            disabled={busy}
            className="flex items-center gap-2 bg-rose-600 hover:bg-rose-500 disabled:opacity-50 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors"
          >
            <Square size={14} fill="currentColor" /> Stop hub
          </button>
        ) : (
          <button
            type="button"
            onClick={onStart}
            disabled={busy}
            className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors"
          >
            <Play size={14} fill="currentColor" /> Start hub
          </button>
        )}
      </header>
      {error && (
        <p role="alert" className="text-xs text-rose-300 bg-rose-950/50 border border-rose-900 rounded px-2 py-1">
          {error}
        </p>
      )}
      <ul className="divide-y divide-slate-800">
        <StatusRow name="crypto-daemon" role="Go exchange feeds" view={daemonView(status.crypto)} />
        <StatusRow name="loopback" role="Go → Rust frame link" view={linkView(status.loopback)} />
        <StatusRow name="hft_daemon" role="C++ matching engine" view={daemonView(status.hft)} />
        <StatusRow name="shm" role="C++ → Rust metrics block" view={linkView(status.shm)} />
      </ul>
    </section>
  );
}

export default DaemonStatusPanel;
