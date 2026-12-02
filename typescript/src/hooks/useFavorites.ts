import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";

/**
 * @module hooks/useFavorites
 * @description Manages user's favorite markets with secure Vault persistence.
 */

/**
 * A market the user has starred. Persisted (encrypted) in the backend Vault.
 */
export interface FavoriteMarket {
  /** Market ID; the Vault key used by `add_favorite` / `remove_favorite`. */
  id: string;
  /** Short display ticker (persisted as `"UNK"` when empty). */
  symbol: string;
  /** Human-readable market name or question. */
  name: string;
  /**
   * Epoch milliseconds when the market was starred in this session. Only set
   * by `addFavorite`; entries loaded from the Vault do not carry it.
   */
  addedAt?: number;
  /**
   * Streaming metadata (Polymarket market ID and outcome token IDs), stored
   * in the Vault as `metadata_json` so the market can be streamed again later.
   */
  marketData?: {
    /** Market ID or slug passed to `stream_polymarket_prices`. */
    id: string;
    /** Outcome token IDs and display names (for example Yes/No). */
    outcomes?: Array<{ id: string; name: string }>;
  };
}

/**
 * Custom hook to manage favorite markets with backend Vault persistence.
 *
 * Loads favorites once on mount via the `get_favorites` Tauri command and
 * keeps a local copy that `addFavorite` / `removeFavorite` update after the
 * `add_favorite` / `remove_favorite` commands succeed. All three commands
 * need an unlocked Vault: a `"Vault is locked"` response is ignored silently
 * (the list stays empty), so call `refreshFavorites()` after unlocking.
 *
 * Operations never throw: add/remove report their outcome, and refresh
 * reports backend failures, through `lastMessage` / `isError`, so a single
 * toast can display all results.
 *
 * Each call to `useFavorites()` owns independent state; share one instance
 * (for example from `App`) and pass it down so all views stay in sync.
 *
 * @returns An object containing:
 * - `favorites`: Current favorite markets.
 * - `favoriteIds`: `Set` of favorite IDs for O(1) membership checks.
 * - `addFavorite(market)`: Async; persists a market and appends it locally.
 * - `removeFavorite(marketId)`: Async; deletes a market from the Vault and the list.
 * - `isFavorite(marketId)`: Whether `marketId` is currently a favorite.
 * - `toggleFavorite(market)`: Async; adds or removes depending on `isFavorite`.
 * - `refreshFavorites()`: Async; reloads the list from the Vault.
 * - `lastMessage`: Human-readable result of the last operation, or `null`.
 * - `isError`: Whether `lastMessage` describes a failure.
 * - `setLastMessage`: Setter used to clear the message (for example after a toast timeout).
 *
 * @example
 * ```tsx
 * function Root() {
 *   // One shared instance; children receive what they need via props.
 *   const { favorites, favoriteIds, toggleFavorite, lastMessage, isError } = useFavorites();
 *
 *   return (
 *     <>
 *       {lastMessage && <Toast error={isError}>{lastMessage}</Toast>}
 *       <MarketList favoriteIds={favoriteIds} onToggleFavorite={toggleFavorite} />
 *       <FavoritesPanel favorites={favorites} />
 *     </>
 *   );
 * }
 * ```
 */
export function useFavorites() {
  const [favorites, setFavorites] = useState<FavoriteMarket[]>([]);
  const isLoaded = useRef(false);

  const [lastMessage, setLastMessage] = useState<string | null>(null);
  const [isError, setIsError] = useState(false);

  const refreshFavorites = useCallback(async () => {
    try {
      const response: any = await invoke("get_favorites");
      if (response.success && response.data) {
        const mapped: FavoriteMarket[] = response.data.map((f: any) => {
          let marketData = {};
          try {
            marketData = JSON.parse(f.metadata_json);
          } catch (e) {
            console.warn("Failed to parse metadata for", f.id, e);
          }
          return {
            id: f.id,
            symbol: f.symbol,
            name: f.name,
            marketData,
          };
        });
        setFavorites(mapped);
        setIsError(false);
      } else if (!response.success && response.message !== "Vault is locked") {
        console.error("❌ Favorites fetch failed:", response.message);
        setLastMessage(response.message);
        setIsError(true);
      }
    } catch (e) {
      console.warn("Vault might be locked or uninitialized:", e);
    } finally {
      isLoaded.current = true;
    }
  }, []);

  // Load favorites on mount
  useEffect(() => {
    refreshFavorites();
  }, [refreshFavorites]);

  const favoriteIds = useMemo(
    () => new Set(favorites.map((f: FavoriteMarket) => f.id)),
    [favorites],
  );

  const addFavorite = useCallback(
    async (market: Omit<FavoriteMarket, "addedAt">) => {
      try {
        const metadata_json = JSON.stringify(market.marketData || {});
        const response: any = await invoke("add_favorite", {
          id: String(market.id),
          symbol: market.symbol || "UNK",
          name: market.name || "Unknown Market",
          metadataJson: metadata_json,
        });

        if (response.success) {
          console.log("⭐ Added to favorites:", market.id);
          setLastMessage(`Added ${market.name} to favorites`);
          setIsError(false);
          setFavorites((prev) => {
            if (prev.some((f) => f.id === market.id)) return prev;
            return [...prev, { ...market, addedAt: Date.now() }];
          });
        } else {
          console.error("❌ Failed to add favorite:", response.message);
          setLastMessage(`Failed to add favorite: ${response.message}`);
          setIsError(true);
        }
      } catch (e) {
        console.error("❌ Failed to add favorite:", e);
        setLastMessage(`System error adding favorite: ${e}`);
        setIsError(true);
      }
    },
    [],
  );

  const removeFavorite = useCallback(async (marketId: string) => {
    try {
      const response: any = await invoke("remove_favorite", { id: String(marketId) });
      if (response.success) {
        console.log("🗑️ Removed from favorites:", marketId);
        setLastMessage(`Removed from favorites`);
        setIsError(false);
        setFavorites((prev) => prev.filter((f) => f.id !== marketId));
      } else {
        setLastMessage(`Failed to remove favorite: ${response.message}`);
        setIsError(true);
      }
    } catch (e) {
      console.error("❌ Failed to remove favorite:", e);
      setLastMessage(`System error removing favorite: ${e}`);
      setIsError(true);
    }
  }, []);

  const isFavorite = useCallback(
    (marketId: string) => {
      return favoriteIds.has(marketId);
    },
    [favoriteIds],
  );

  const toggleFavorite = useCallback(
    async (market: Omit<FavoriteMarket, "addedAt">) => {
      if (isFavorite(market.id)) {
        await removeFavorite(market.id);
      } else {
        await addFavorite(market);
      }
    },
    [isFavorite, addFavorite, removeFavorite],
  );

  return {
    favorites,
    favoriteIds,
    addFavorite,
    removeFavorite,
    isFavorite,
    toggleFavorite,
    refreshFavorites,
    lastMessage,
    isError,
    setLastMessage,
  };
}
