import { useState, useEffect, useCallback, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useStreamingGuard } from "./useStreamingGuard";

/**
 * @module hooks/useArena
 * @description Provides a React hook for managing the real-time trading arena simulation.
 * Respects the global streaming control - simulation will not start if streaming is disabled.
 */

/**
 * A single resting order in the simulated order book, as serialized by the
 * Rust arena (`snake_case` field names are kept verbatim from the backend).
 */
export interface Order {
  /** Engine-assigned order ID, unique within one simulation run. */
  id: number;
  /** Limit price. */
  price: number;
  /** Original order size. */
  quantity: number;
  /** Size already matched; `quantity - filled` is still resting. */
  filled: number;
  /** Book side: `"Bid"` (buy) or `"Ask"` (sell). */
  side: "Bid" | "Ask";
  /**
   * Order type as reported by the matching engine. The Rust `OrderType` enum
   * has more variants (stop, FOK/IOC, pegged, ...) than this union lists.
   */
  order_type: "Limit" | "Market";
  /** Engine timestamp at which the order entered the book. */
  timestamp: number;
}

/**
 * A price level in the book, containing multiple orders.
 */
export interface PriceLevel {
  /** Price shared by every order at this level. */
  price: number;
  /** Orders resting at this level, in time priority. */
  orders: Order[];
  /** Sum of the remaining quantity of `orders`. */
  total_quantity: number;
}

/**
 * Snapshot of the current state of the order book.
 *
 * Both sides arrive as plain objects keyed by the engine's integer price tick
 * (price multiplied by the book's precision, serialized as a string). Because
 * JavaScript iterates integer-like keys in ascending numeric order, key order
 * is not the book's priority order: consumers that need best-first ordering
 * must sort `Object.values(...)` by `price` themselves.
 */
export interface OrderBook {
  /** Bid levels keyed by price tick; sort by `price` descending for best-first. */
  bids: Record<string, PriceLevel>;
  /** Ask levels keyed by price tick; sort by `price` ascending for best-first. */
  asks: Record<string, PriceLevel>;
  /** Server-side timestamp */
  timestamp: number;
}

/**
 * Payload of the `arena-update` Tauri event.
 *
 * Emitted by the `start_simulation` loop (`typescript/src-tauri/src/commands/simulation.rs`)
 * roughly every 100 ms while the simulation runs. Mirrors the Rust
 * `ArenaUpdate` struct in `typescript/src-tauri/src/state.rs`.
 */
export interface ArenaUpdate {
  /** Current simulation step */
  step: number;
  /** Current mid-price */
  price: number;
  /** Total account value in USDC */
  portfolio_value: number;
  /** Current real-time risk score (0-100) */
  risk_score: number;
  /** Current peak-to-trough drawdown */
  current_drawdown: number;
  /** Value at Risk (VaR) */
  current_var: number;
  /** Current orderbook state */
  orderbook: OrderBook;
  /**
   * Active algorithmic execution orders. Each entry is a serde externally
   * tagged enum: a single-key object such as `{ TWAP: { total_quantity,
   * executed_quantity, start_step, end_step, side } }`.
   */
  algo_orders: any[];
  /** Current position */
  position: number;
  /** Whether market maker mode is active */
  mm_active: boolean;
  /** Realized PnL from market making */
  mm_realized_pnl: number;
  /** Cumulative P&L */
  pnl: number;
  /** Return percentage */
  return_pct: number;
  /** Maximum drawdown */
  max_drawdown: number;
  /** Rolling volatility */
  volatility: number;
}

/**
 * Custom hook to manage real-time arena state and simulation controls.
 *
 * Listens for `arena-update` events from the Tauri backend and maintains
 * state for the latest update, tick history, and simulation status.
 * Simulation control goes through the `start_simulation` and
 * `stop_simulation` Tauri commands.
 *
 * **Streaming Guard**: This hook respects the global streaming control
 * (see {@link useStreamingGuard}). While streaming is gated (master toggle
 * off or user logged out) no event listener is registered, `start()` is a
 * no-op, and a simulation this hook started is stopped automatically.
 *
 * Each component that calls `useArena()` gets its own listener and its own
 * `isRunning` flag. `isRunning` only reflects `start()`/`stop()` calls made
 * through that hook instance, not simulations started elsewhere.
 *
 * @returns An object containing:
 * - `data`: The latest `ArenaUpdate`, or `null` before the first event.
 * - `history`: Rolling window of the last 200 `ArenaUpdate` snapshots (about
 *   20 s at the backend's ~100 ms emit interval), oldest first.
 * - `isRunning`: Whether this hook instance has a simulation running.
 * - `start`: Starts the backend simulation (no-op while streaming is gated).
 * - `stop`: Stops the backend simulation.
 * - `isGlobalStreamingEnabled`: Current state of the global streaming toggle.
 *
 * @example
 * ```tsx
 * function SimulationPanel() {
 *   const { data, history, isRunning, start, stop } = useArena();
 *
 *   return (
 *     <div>
 *       <button onClick={isRunning ? stop : start}>
 *         {isRunning ? "Stop" : "Start"} simulation
 *       </button>
 *       <p>Step {data?.step ?? 0}, mid {data?.price.toFixed(3) ?? "-"}</p>
 *       <PriceChart data={history} />
 *     </div>
 *   );
 * }
 * ```
 */
export function useArena() {
  const [data, setData] = useState<ArenaUpdate | null>(null);
  const [history, setHistory] = useState<ArenaUpdate[]>([]);
  const [isRunning, setIsRunning] = useState(false);

  // --- STREAMING GUARD: Get global streaming state ---
  const { canStream, isGlobalStreamingEnabled } = useStreamingGuard();

  // Track running state for cleanup effects
  const isRunningRef = useRef(false);
  isRunningRef.current = isRunning;

  // --- STREAMING GUARD: Auto-stop when global streaming is disabled or logged out ---
  useEffect(() => {
    if (!canStream && isRunningRef.current) {
      console.log("🛑 Streaming gated - stopping arena simulation");
      invoke("stop_simulation")
        .then(() => setIsRunning(false))
        .catch(console.error);
    }
  }, [canStream]);

  useEffect(() => {
    // --- STREAMING GUARD: Don't set up listener if streaming is gated ---
    if (!canStream) {
      return;
    }

    const unlistenPromise = listen<ArenaUpdate>("arena-update", (event) => {
      const update = event.payload;
      setData(update);
      setHistory((prev) => {
        const newHistory = [...prev, update];
        // Limit history to last 200 points to keep chart performant
        if (newHistory.length > 200) return newHistory.slice(-200);
        return newHistory;
      });
    });

    return () => {
      unlistenPromise.then((unlisten) => unlisten());
    };
  }, [canStream]);

  /**
   * Starts the simulation on the backend.
   * Sets `isRunning` to true upon successful invocation.
   *
   * **Note**: This is a no-op if global streaming is disabled.
   */
  const start = useCallback(() => {
    // --- STREAMING GUARD: Prevent start if streaming is disabled ---
    if (!canStream) {
      console.warn(
        "⚠️ Cannot start arena simulation: streaming is gated (check toggle or login)",
      );
      return;
    }

    invoke("start_simulation")
      .then(() => setIsRunning(true))
      .catch(console.error);
  }, [canStream]);

  /**
   * Stops the simulation on the backend.
   * Sets `isRunning` to false upon successful invocation.
   */
  const stop = useCallback(() => {
    invoke("stop_simulation")
      .then(() => setIsRunning(false))
      .catch(console.error);
  }, []);

  return { data, history, isRunning, start, stop, isGlobalStreamingEnabled };
}
