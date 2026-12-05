import { describe, it, expect } from "vitest";
import { toHeikinAshi } from "../../utils/heikinAshi";

describe("toHeikinAshi", () => {
    it("returns an empty array for empty input", () => {
        expect(toHeikinAshi([])).toEqual([]);
    });

    it("seeds the first candle with (open + close) / 2", () => {
        const [first] = toHeikinAshi([{ time: 1, open: 10, high: 14, low: 8, close: 12 }]);
        expect(first.close).toBeCloseTo((10 + 14 + 8 + 12) / 4);
        expect(first.open).toBeCloseTo((10 + 12) / 2);
        expect(first.high).toBe(14);
        expect(first.low).toBe(8);
        expect(first.value).toBe(first.close);
    });

    it("derives each open from the previous HA candle", () => {
        const ha = toHeikinAshi([
            { time: 1, open: 10, high: 14, low: 8, close: 12 },
            { time: 2, open: 12, high: 13, low: 11, close: 11.5 },
        ]);
        const prev = ha[0];
        const second = ha[1];
        expect(second.open).toBeCloseTo((prev.open! + prev.close!) / 2);
        expect(second.close).toBeCloseTo((12 + 13 + 11 + 11.5) / 4);
        expect(second.high).toBe(Math.max(13, second.open!, second.close!));
        expect(second.low).toBe(Math.min(11, second.open!, second.close!));
    });

    it("falls back to value for live ticks without OHLC instead of zero", () => {
        const ha = toHeikinAshi([
            { time: 1, open: 0.5, high: 0.52, low: 0.49, close: 0.51 },
            { time: 2, value: 0.53 },
        ]);
        const tick = ha[1];
        expect(tick.close).toBeCloseTo(0.53);
        expect(tick.low!).toBeGreaterThan(0.4);
        expect(tick.high!).toBeGreaterThanOrEqual(0.53);
    });

    it("sorts by time and skips points without any price", () => {
        const ha = toHeikinAshi([
            { time: 3, close: 3 },
            { time: 1, close: 1 },
            { time: 2 },
        ]);
        expect(ha.map((p) => p.time)).toEqual([1, 3]);
    });
});
