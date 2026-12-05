/**
 * @module utils/heikinAshi
 * @description Heikin-Ashi presentation transform for candle data.
 */

/**
 * A chart point: either a single value (live tick) or a full OHLC candle.
 * Structurally identical to `ChartDataPoint` in `TerminalChart`.
 */
export interface CandlePoint {
  /** Unix timestamp in seconds. */
  time: number;
  /** Single value (used when OHLC is absent, e.g. live ticks). */
  value?: number;
  /** Open price. */
  open?: number;
  /** High price. */
  high?: number;
  /** Low price. */
  low?: number;
  /** Close price. */
  close?: number;
}

/**
 * Resolves a point to a full OHLC candle, falling back to `value` for
 * missing fields (live ticks only carry `value`). Returns `null` when the
 * point carries no price at all.
 */
function toOhlc(d: CandlePoint) {
  const close = d.close ?? d.value;
  if (close === undefined || !Number.isFinite(close)) return null;
  const open = d.open ?? close;
  const high = d.high ?? Math.max(open, close);
  const low = d.low ?? Math.min(open, close);
  return { open, high, low, close };
}

/**
 * Converts candles to Heikin-Ashi candles.
 *
 * - HA close = (open + high + low + close) / 4
 * - HA open  = (previous HA open + previous HA close) / 2, seeded with
 *   (open + close) / 2 for the first candle
 * - HA high  = max(high, HA open, HA close)
 * - HA low   = min(low, HA open, HA close)
 *
 * Input is sorted by time first; points without any price are skipped.
 * `value` of each output point is set to its HA close.
 *
 * @param data Candles or ticks in any order.
 * @returns Heikin-Ashi candles in ascending time order.
 */
export function toHeikinAshi(data: CandlePoint[]): CandlePoint[] {
  const sorted = [...data].sort((a, b) => a.time - b.time);
  const result: CandlePoint[] = [];
  let prevOpen: number | null = null;
  let prevClose: number | null = null;

  for (const point of sorted) {
    const c = toOhlc(point);
    if (!c) continue;

    const haClose: number = (c.open + c.high + c.low + c.close) / 4;
    const haOpen: number =
      prevOpen === null || prevClose === null
        ? (c.open + c.close) / 2
        : (prevOpen + prevClose) / 2;
    const haHigh = Math.max(c.high, haOpen, haClose);
    const haLow = Math.min(c.low, haOpen, haClose);

    result.push({
      time: point.time,
      open: haOpen,
      high: haHigh,
      low: haLow,
      close: haClose,
      value: haClose,
    });
    prevOpen = haOpen;
    prevClose = haClose;
  }

  return result;
}
