import { useState, useEffect, useCallback, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useStreaming, StreamingStats } from "../context/StreamingContext";

/**
 * @module hooks/usePolymarket
 * @description Provides a React hook for interacting with Polymarket real-time price streams.
 * Respects the global streaming control - streams will not start if streaming is disabled.
 */

/**
 * One tradable outcome of a Polymarket market.
 */
export interface OutcomeInfo {
  /** CLOB token ID; streamed prices are keyed by this value in `livePrices`. */
  id: string;
  /** Display name (for example `"Yes"`, `"No"`, or a candidate's name). */
  name: string;
}

/**
 * Metadata for a Polymarket market.
 */
export interface MarketMetadata {
  /** The title or question of the market. */
  title: string;
  /** List of possible outcomes and their IDs. */
  outcomes: OutcomeInfo[];
}

/**
 * Custom hook to manage Polymarket live price streaming and metadata.
 *
 * Listens for `polymarket-streaming-event` events from the Tauri backend.
 * Each payload carries a `type` discriminator:
 * - `"data"`: `{ asset_id, price }`, merged into `livePrices`.
 * - `"health"`: `{ latency_ms, msgs_per_sec }`, forwarded to the shared
 *   `StreamingContext` stats.
 * - `"status"`: `{ status, message }`, forwarded to the shared
 *   `StreamingContext` stats (read by `StreamStatusIndicator`).
 *
 * The backend controls every Polymarket stream through one shared
 * `ws_running` flag, and every hook instance receives every
 * `polymarket-streaming-event`. Call this hook once (as `App` does) and pass
 * its results down rather than mounting several independent instances.
 *
 * **Streaming Guard**: This hook respects the global streaming control and
 * login state from `StreamingContext` (it must be rendered inside a
 * `StreamingProvider`). While streaming is gated, no event listener is
 * registered, `startStream()` rejects, and an active stream is stopped
 * (`livePrices` and `activeMarket` are cleared once the backend confirms).
 *
 * @returns An object containing:
 * - `livePrices`: Latest price per outcome token ID (`OutcomeInfo.id`).
 * - `isStreaming`: Whether a price stream is active (set optimistically
 *   before the backend confirms).
 * - `activeMarket`: Metadata of the currently streamed market, or `null`.
 * - `startStream(marketSource, metadata?)`: Async. `marketSource` is a
 *   Polymarket market ID, slug or market URL (the backend resolver takes the
 *   last path segment of a URL).
 *   Clears old prices, shows `metadata` immediately if given, then calls
 *   `stream_polymarket_prices` and replaces `activeMarket` with the metadata
 *   the backend resolved. Rejects when streaming is gated or the backend
 *   fails.
 * - `stopStream()`: Async; calls `stop_polymarket_stream` and clears prices
 *   and market. No-op when no stream is active. Never rejects. Its identity
 *   is stable, so it is safe in effect dependency arrays.
 * - `setActiveMarket`: React state setter to override the displayed market.
 * - `isGlobalStreamingEnabled`: Current state of the global streaming toggle.
 *
 * @example
 * ```tsx
 * function MarketTicker({ slug }: { slug: string }) {
 *   const { livePrices, activeMarket, startStream, stopStream } = usePolymarket();
 *
 *   useEffect(() => {
 *     startStream(slug).catch((e) => console.warn("stream not started:", e));
 *     return () => {
 *       stopStream();
 *     };
 *   }, [slug, startStream, stopStream]);
 *
 *   return (
 *     <ul>
 *       {activeMarket?.outcomes.map((o) => (
 *         <li key={o.id}>
 *           {o.name}: {livePrices[o.id]?.toFixed(3) ?? "-"}
 *         </li>
 *       ))}
 *     </ul>
 *   );
 * }
 * ```
 */
export function usePolymarket() {
  const [livePrices, setLivePrices] = useState<Record<string, number>>({});
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeMarket, setActiveMarket] = useState<MarketMetadata | null>(null);

  // --- STREAMING GUARD: Get global streaming state and stats setter ---
  const { isGlobalStreamingEnabled, isLoggedIn, setStats } = useStreaming();
  const canStream = isGlobalStreamingEnabled && isLoggedIn;

  // Use a ref to track streaming state for stable callbacks
  const streamingRef = useRef(false);

  // --- STREAMING GUARD: Auto-disconnect when streaming is gated (toggle off or logged out) ---
  useEffect(() => {
    if (!canStream && streamingRef.current) {
      console.log("🛑 Streaming gated - stopping Polymarket stream");
      setIsStreaming(false);
      streamingRef.current = false;

      invoke("stop_polymarket_stream")
        .then(() => {
          setLivePrices({});
          setActiveMarket(null);
          setStats({
            latencyMs: 0,
            msgsPerSec: 0,
            status: "idle",
            statusMessage: "Stream stopped",
          });
        })
        .catch(console.error);
    }
  }, [canStream, setStats]);

  useEffect(() => {
    // --- STREAMING GUARD: Don't set up listener if streaming is gated ---
    if (!canStream) {
      return;
    }

    let unlisten: (() => void) | undefined;

    const setupListener = async () => {
      console.log("📡 Setting up polymarket-streaming-event listener...");
      unlisten = await listen<any>("polymarket-streaming-event", (event) => {
        const payload = event.payload;

        if (payload.type === "data") {
          setLivePrices((prev: Record<string, number>) => ({
            ...prev,
            [payload.asset_id]: payload.price,
          }));
        } else if (payload.type === "health") {
          setStats((prev: StreamingStats) => ({
            ...prev,
            latencyMs: payload.latency_ms,
            msgsPerSec: payload.msgs_per_sec,
          }));
        } else if (payload.type === "status") {
          setStats((prev: StreamingStats) => ({
            ...prev,
            status: payload.status as any,
            statusMessage: payload.message,
          }));
        }
      });
      console.log("✓ Event listener setup complete");
    };

    setupListener();

    return () => {
      console.log("🔌 Cleaning up polymarket event listener");
      if (unlisten) unlisten();
    };
  }, [canStream, setStats]);

  const startStream = useCallback(
    async (marketSource: string, metadata?: MarketMetadata) => {
      // --- STREAMING GUARD: Prevent start if streaming is disabled ---
      if (!canStream) {
        console.warn(
          "⚠️ Cannot start Polymarket stream: streaming is gated (check toggle or login)",
        );
        throw new Error(
          "Streaming is gated. Ensure you are logged in and master switch is ON.",
        );
      }

      console.log("🚀 Starting Polymarket stream for:", marketSource);

      // Clear old prices and update state
      setLivePrices({});
      setIsStreaming(true);
      streamingRef.current = true;

      if (metadata) {
        setActiveMarket(metadata);
      }

      try {
        // Now returns actual metadata from the backend
        const resolvedMetadata: MarketMetadata = await invoke(
          "stream_polymarket_prices",
          { marketSource },
        );
        console.log(
          "✓ Stream started with resolved metadata:",
          resolvedMetadata,
        );
        setActiveMarket(resolvedMetadata);
      } catch (e) {
        console.error("❌ Failed to start stream:", e);
        setIsStreaming(false);
        streamingRef.current = false;
        throw e;
      }
    },
    [canStream],
  );

  const stopStream = useCallback(async () => {
    if (!streamingRef.current) return;

    console.log("🛑 Stopping Polymarket stream...");
    setIsStreaming(false);
    streamingRef.current = false;

    try {
      await invoke("stop_polymarket_stream");
      setLivePrices({});
      setActiveMarket(null);
    } catch (e) {
      console.error("❌ Failed to stop stream:", e);
      setLivePrices({});
      setActiveMarket(null);
    }
  }, []); // Stable identity

  return {
    livePrices,
    isStreaming,
    activeMarket,
    startStream,
    stopStream,
    setActiveMarket,
    isGlobalStreamingEnabled,
  };
}
