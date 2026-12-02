/**
 * @module hooks/usePaperTrading
 * @description React hook for the virtual (paper) trading account kept by
 * the Rust backend: account snapshot, paper-mode toggle and account reset.
 */
import { useState, useEffect, useCallback } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

/**
 * Paper trading account snapshot. Mirrors the Rust `PaperAccount` in
 * `rust/src/simulation/paper_trading.rs`.
 */
export interface PaperAccount {
    /** Available virtual cash. */
    balance: number;
    /** Total equity: `balance` plus unrealized P&L. */
    equity: number;
    /** Open positions: asset symbol to signed quantity (negative means short). */
    positions: Record<string, number>;
    /** Resting paper orders (simulation `Order` objects: `id`, `price`, `quantity`, `side`, ...). */
    orders: any[];
}

/**
 * Hook exposing the backend paper trading account.
 *
 * On mount it fetches the account (`get_paper_account`) and the mode flag
 * (`is_paper_mode_active`), then keeps `account` current from the
 * `paper-update` event. That event is emitted by the arena simulation loop
 * (about every 100 ms, after paper fills are checked against the simulated
 * book), so `account` only changes while the simulation is running or after
 * `resetAccount`.
 *
 * Every component that calls the hook keeps its own copy of `isActive`:
 * toggling in one place does not update another mounted instance until it
 * remounts. Errors are logged, never thrown.
 *
 * @returns An object containing:
 * - `account`: Latest `PaperAccount`, or `null` until the first fetch resolves.
 * - `isActive`: Whether paper mode is enabled (as last read or set by this instance).
 * - `toggleMode(active)`: Async; calls `toggle_paper_mode` and updates `isActive`.
 * - `resetAccount(initialBalance = 100000)`: Async; calls `reset_paper_account`
 *   (which also persists the account to `paper_account.json`) and re-fetches it.
 *
 * @example
 * ```tsx
 * function PaperModeBadge() {
 *   const { account, isActive, toggleMode, resetAccount } = usePaperTrading();
 *   if (!account) return null;
 *
 *   return (
 *     <div>
 *       <label>
 *         <input type="checkbox" checked={isActive} onChange={(e) => toggleMode(e.target.checked)} />
 *         Paper mode
 *       </label>
 *       <span>Equity ${account.equity.toFixed(2)}</span>
 *       <button onClick={() => resetAccount(50_000)}>Reset to $50k</button>
 *     </div>
 *   );
 * }
 * ```
 */
export function usePaperTrading() {
    const [account, setAccount] = useState<PaperAccount | null>(null);
    const [isActive, setIsActive] = useState(false);

    useEffect(() => {
        // Initial fetch
        invoke<PaperAccount>("get_paper_account").then(setAccount).catch(console.error);
        invoke<boolean>("is_paper_mode_active").then(setIsActive).catch(console.error);

        // Listen for updates from simulation loop
        const unlistenPromise = listen<PaperAccount>("paper-update", (event) => {
            setAccount(event.payload);
        });

        return () => {
            unlistenPromise.then((unlisten) => unlisten());
        };
    }, []);

    const toggleMode = useCallback(async (active: boolean) => {
        try {
            await invoke("toggle_paper_mode", { active });
            setIsActive(active);
        } catch (e) {
            console.error("Failed to toggle paper mode", e);
        }
    }, []);

    const resetAccount = useCallback(async (initialBalance: number = 100000) => {
        try {
            await invoke("reset_paper_account", { initialBalance });
            const newAccount = await invoke<PaperAccount>("get_paper_account");
            setAccount(newAccount);
        } catch (e) {
            console.error("Failed to reset paper account", e);
        }
    }, []);

    return { account, isActive, toggleMode, resetAccount };
}
