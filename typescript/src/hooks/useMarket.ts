/**
 * @module hooks/useMarket
 * @description React hook for market search, one-off market data and live
 * price streaming on whichever exchange is currently active (see
 * `useExchange`).
 */
import { useState, useCallback, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

/**
 * One market returned by `search_exchange_markets`. Mirrors the Rust
 * `MarketSearchResult` in `rust/src/web/exchanges/mod.rs`.
 */
export interface MarketSearchResult {
    /** Exchange-native market ID. */
    id: string;
    /** Market title or question. */
    title: string;
    /** Optional long description. */
    description?: string;
    /** Outcome display names (for example `["Yes", "No"]`). */
    outcomes: string[];
    /** Outcome token IDs, index-aligned with `outcomes`. */
    token_ids: string[];
    /** Traded volume, when the exchange reports it. */
    volume?: number;
    /** Available liquidity, when the exchange reports it. */
    liquidity?: number;
    /** Whether the market is currently open for trading. */
    active: boolean;
}

/**
 * Top-of-book snapshot returned by `get_exchange_market_data`. Mirrors the
 * Rust `MarketData` in `rust/src/web/exchanges/mod.rs`.
 */
export interface MarketData {
    /** Symbol the snapshot is for. */
    symbol: string;
    /** Last traded (or reference) price. */
    price: number;
    /** Traded volume as reported by the exchange. */
    volume: number;
    /** Best bid price. */
    best_bid: number;
    /** Best ask price. */
    best_ask: number;
}

/**
 * Payload of the `price-update` Tauri event emitted by the
 * `stream_exchange_prices` background task.
 */
export interface PriceUpdate {
    /** Name of the exchange that produced the tick. */
    exchange: string;
    /** Symbol the price belongs to; used as the `livePrices` key. */
    symbol: string;
    /** Latest price. */
    price: number;
}

/**
 * Hook for searching and interacting with markets on the active exchange.
 *
 * Registers a `price-update` event listener for its whole lifetime and folds
 * each tick into `livePrices`. Unlike `usePolymarket` and `useArena`, this
 * hook does not consult the global streaming guard; callers decide when to
 * call `startStream`.
 *
 * Errors from the backend are logged, never thrown: a failed search yields
 * an empty `searchResults`, and a failed `getMarketData` resolves to `null`.
 * Overlapping searches are not cancelled, so the last response to arrive
 * wins; debounce the query on the caller side.
 *
 * @returns An object containing:
 * - `searchResults`: Results of the most recent `searchMarkets` call.
 * - `isSearching`: `true` while a search request is in flight.
 * - `livePrices`: Latest streamed price per symbol (`PriceUpdate.symbol` to price).
 * - `searchMarkets(query, limit = 20)`: Async; calls `search_exchange_markets`.
 *   An empty `query` clears the results without calling the backend.
 * - `startStream(symbols)`: Async; asks the backend (`stream_exchange_prices`)
 *   to stream prices for `symbols` as `price-update` events.
 * - `getMarketData(symbol)`: Async; resolves to a `MarketData` snapshot from
 *   `get_exchange_market_data`, or `null` on error.
 *
 * @example
 * ```tsx
 * function MarketSearch() {
 *   const { searchResults, isSearching, searchMarkets, getMarketData } = useMarket();
 *   const [quote, setQuote] = useState<MarketData | null>(null);
 *
 *   return (
 *     <>
 *       <input onChange={(e) => searchMarkets(e.target.value, 10)} />
 *       {isSearching && <Spinner />}
 *       {searchResults.map((m) => (
 *         <button key={m.id} onClick={async () => setQuote(await getMarketData(m.id))}>
 *           {m.title}
 *         </button>
 *       ))}
 *       {quote && <span>{quote.best_bid} / {quote.best_ask}</span>}
 *     </>
 *   );
 * }
 * ```
 */
export function useMarket() {
    const [searchResults, setSearchResults] = useState<MarketSearchResult[]>([]);
    const [isSearching, setIsSearching] = useState(false);
    const [livePrices, setLivePrices] = useState<Record<string, number>>({});

    useEffect(() => {
        let unlisten: (() => void) | undefined;
        const setupListener = async () => {
            unlisten = await listen<PriceUpdate>("price-update", (event) => {
                setLivePrices((prev) => ({
                    ...prev,
                    [event.payload.symbol]: event.payload.price,
                }));
            });
        };
        setupListener();
        return () => { if (unlisten) unlisten(); };
    }, []);

    /**
     * Search for markets on the active exchange.
     */
    const searchMarkets = useCallback(async (query: string, limit: number = 20) => {
        if (!query) {
            setSearchResults([]);
            return;
        }
        setIsSearching(true);
        try {
            const results: MarketSearchResult[] = await invoke("search_exchange_markets", { query, limit });
            setSearchResults(results || []);
        } catch (e) {
            console.error("Market search failed:", e);
            setSearchResults([]);
        } finally {
            setIsSearching(false);
        }
    }, []);

    /**
     * Start streaming prices for a list of symbols.
     */
    const startStream = useCallback(async (symbols: string[]) => {
        try {
            await invoke("stream_exchange_prices", { symbols });
        } catch (e) {
            console.error("Failed to start price stream:", e);
        }
    }, []);

    /**
     * Get current market data for a specific symbol.
     */
    const getMarketData = useCallback(async (symbol: string): Promise<MarketData | null> => {
        try {
            return await invoke("get_exchange_market_data", { symbol });
        } catch (e) {
            console.error("Failed to fetch market data:", e);
            return null;
        }
    }, []);

    return {
        searchResults,
        isSearching,
        livePrices,
        searchMarkets,
        startStream,
        getMarketData,
    };
}
