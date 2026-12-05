import { describe, expect, it } from "vitest";
import {
    formatSignedMoney,
    formatSignedPercent,
    summarizeUnrealized,
} from "../../../components/portfolio/unrealizedPnl";

describe("summarizeUnrealized", () => {
    it("sums the mock book to +224.35 and a percent of entry notional", () => {
        const summary = summarizeUnrealized([
            { pnl: 459.85, entry: 64200.5, size: 0.5 },
            { pnl: -700.5, entry: 3450.2, size: 10 },
            { pnl: 465, entry: 145.2, size: 150 },
        ]);

        expect(summary.pnl).toBeCloseTo(224.35);
        expect(summary.pct).toBeCloseTo((224.35 / 88382.25) * 100);
        expect(formatSignedMoney(summary.pnl)).toBe("+$224.35");
        expect(formatSignedPercent(summary.pct)).toBe("+0.25%");
    });

    it("reports a negative total and a zero percent when there is no notional", () => {
        expect(summarizeUnrealized([{ pnl: -10, entry: 0, size: 1 }])).toEqual({
            pnl: -10,
            pct: 0,
        });
        expect(formatSignedMoney(-10)).toBe("-$10.00");
        expect(formatSignedPercent(-1.5)).toBe("-1.50%");
    });
});
