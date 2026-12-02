/**
 * @module hooks/useExchange
 * @description React hook exposing the backend's exchange registry: which
 * exchange connectors exist and which one is active for market search, market
 * data and price streaming.
 */
import { useState, useEffect, useCallback } from "react";
import { invoke } from "@tauri-apps/api/core";

/**
 * Hook to manage active exchange state and listing.
 *
 * On mount it calls the `list_exchanges` and `get_active_exchange` Tauri
 * commands once. Changing the active exchange calls `set_active_exchange`,
 * which switches the backend `ExchangeManager`, so every consumer that reads
 * from the active exchange (for example `useMarket`) is affected, not
 * just this component. Other mounted `useExchange()` instances keep their
 * previously loaded `activeExchange` until they remount.
 *
 * Initialization errors are logged and leave `exchanges` empty and
 * `activeExchange` as `""`; `loading` becomes `false` either way.
 *
 * @returns An object containing:
 * - `exchanges`: Names of the exchanges registered in the backend.
 * - `activeExchange`: Name of the active exchange (`""` until loaded).
 * - `setActiveExchange(name)`: Async; switches the backend's active exchange
 *   and updates local state. Rejects (after logging) if the backend refuses.
 * - `loading`: `true` until the initial fetch settles.
 *
 * @example
 * ```tsx
 * function ExchangePicker() {
 *   const { exchanges, activeExchange, setActiveExchange, loading } = useExchange();
 *   if (loading) return <span>Loading exchanges...</span>;
 *
 *   return (
 *     <select
 *       value={activeExchange}
 *       onChange={(e) => setActiveExchange(e.target.value).catch(() => {})}
 *     >
 *       {exchanges.map((name) => (
 *         <option key={name} value={name}>{name}</option>
 *       ))}
 *     </select>
 *   );
 * }
 * ```
 */
export function useExchange() {
    const [exchanges, setExchanges] = useState<string[]>([]);
    const [activeExchange, setActiveExchangeState] = useState<string>("");
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const init = async () => {
            try {
                const list: string[] = await invoke("list_exchanges");
                const active: string = await invoke("get_active_exchange");
                setExchanges(list);
                setActiveExchangeState(active);
            } catch (e) {
                console.error("Failed to initialize exchanges:", e);
            } finally {
                setLoading(false);
            }
        };
        init();
    }, []);

    const setActiveExchange = useCallback(async (name: string) => {
        try {
            await invoke("set_active_exchange", { name });
            setActiveExchangeState(name);
        } catch (e) {
            console.error("Failed to set active exchange:", e);
            throw e;
        }
    }, []);

    return {
        exchanges,
        activeExchange,
        setActiveExchange,
        loading,
    };
}
