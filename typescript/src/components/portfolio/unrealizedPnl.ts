/**
 * One open position's contribution to the portfolio header.
 */
export interface PnlPosition {
    pnl: number;
    entry: number;
    size: number;
}

/**
 * Unrealized P&L summed from positions, and that sum as a percent of
 * absolute entry notional (`|entry * size|`).
 */
export function summarizeUnrealized(positions: readonly PnlPosition[]): {
    pnl: number;
    pct: number;
} {
    const pnl = positions.reduce((sum, position) => sum + position.pnl, 0);
    const basis = positions.reduce(
        (sum, position) => sum + Math.abs(position.entry * position.size),
        0
    );
    const pct = basis === 0 ? 0 : (pnl / basis) * 100;
    return { pnl, pct };
}

/** `+$1.50` or `-$1.50`, always with a sign and two decimal places. */
export function formatSignedMoney(value: number): string {
    const sign = value >= 0 ? "+" : "-";
    return `${sign}$${Math.abs(value).toFixed(2)}`;
}

/** `+0.25%` or `-0.25%`. */
export function formatSignedPercent(value: number): string {
    const sign = value >= 0 ? "+" : "-";
    return `${sign}${Math.abs(value).toFixed(2)}%`;
}
