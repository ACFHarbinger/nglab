/**
 * Main price chart of the trading terminal (area or candles)
 * with technical indicator overlays, built on Lightweight Charts.
 *
 * @module components/terminal/TerminalChart
 */
import {
  createChart,
  ColorType,
  IChartApi,
  ISeriesApi,
  AreaSeries,
  CandlestickSeries,
  LineSeries,
  Time,
} from "lightweight-charts";
import { useEffect, useRef } from "react";
import { IndicatorConfig } from "../charts/IndicatorOverlay";
import { calculateSMA, calculateEMA, calculateBollingerBands, calculateRSI } from "../../utils/indicators";
import { ChartType } from "../charts/ChartToolbar";

/**
 * Single data point for the chart.
 * Can be simple value (Area) or OHLC (Candle).
 *
 * Fill `value` for area charts and `open`/`high`/`low`/`close` for candles;
 * filling both lets the same array serve either chart type. Missing fields
 * fall back to each other (area uses `value ?? close`, candles use each OHLC
 * field `?? value`), and indicators are computed from `close ?? value`.
 */
export interface ChartDataPoint {
  /** Bar time as a Unix timestamp in seconds; must be unique per point. */
  time: number;
  /** Single price for area charts (and fallback for missing OHLC fields). */
  value?: number;
  /** Candle open. */
  open?: number;
  /** Candle high. */
  high?: number;
  /** Candle low. */
  low?: number;
  /** Candle close; also the input to indicator calculations. */
  close?: number;
}

/**
 * Props for {@link TerminalChart}.
 */
interface TerminalChartProps {
  /** Points to plot, in any order (they are sorted by `time` before drawing). */
  data: ChartDataPoint[];
  /** Area line/fill color as a 6-digit hex string (default `#22c55e`). Ignored for candles. */
  color?: string;
  /**
   * Fixed height in pixels. When omitted the chart takes its container's
   * height at mount time (falling back to 400 px); width always tracks
   * window resizes.
   */
  height?: number;
  /** Indicator overlays to draw (default none); see `IndicatorOverlay`. */
  indicators?: IndicatorConfig[];
  /** Main series style (default `"Area"`). `"HeikinAshi"` draws `data` as plain candles. */
  chartType?: ChartType;
}

/**
 * Lightweight Charts wrapper used by the terminal's Trading tab and by the
 * backtest equity curve.
 *
 * - Draws `data` as an area series or as candlesticks (`"Candle"` and
 *   `"HeikinAshi"` both use the candlestick series; Heikin-Ashi smoothing
 *   must be applied to `data` by the caller).
 * - Recreates the main series when `chartType` or `color` changes and calls
 *   `setData` with the full, time-sorted array whenever `data` changes.
 * - Indicators: SMA and EMA as lines on the main price scale, Bollinger
 *   Bands as upper/middle/lower lines, RSI as a line on its own `rsi`
 *   price scale in the bottom 20% of the pane (the main scale's bottom
 *   margin grows to make room while an RSI is active).
 * - Shows a "Loading chart data..." overlay while `data` is empty. The
 *   chart container stays mounted and every hook runs on each render, so an
 *   instance may safely go from empty to non-empty `data`.
 *
 * @param props - Data, styling and overlays (see `TerminalChartProps`).
 *
 * @example
 * ```tsx
 * <div className="relative h-96">
 *   <TerminalChart
 *     data={[
 *       { time: 1767225600, open: 0.5, high: 0.52, low: 0.49, close: 0.51, value: 0.51 },
 *       { time: 1767225660, open: 0.51, high: 0.53, low: 0.5, close: 0.52, value: 0.52 },
 *     ]}
 *     chartType="Candle"
 *     indicators={[{ id: "sma20", type: "SMA", period: 20, color: "#f59e0b" }]}
 *   />
 * </div>
 * ```
 */
export function TerminalChart({
  data,
  color = "#22c55e",
  height,
  indicators = [],
  chartType = "Area",
}: TerminalChartProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const mainSeriesRef = useRef<ISeriesApi<"Area"> | ISeriesApi<"Candlestick"> | null>(null);

  // Keep track of indicator series to update/remove them. Keys are the
  // indicator `id`, or `${id}-mid|upper|lower` for the three Bollinger lines.
  const indicatorSeriesRefs = useRef<Map<string, ISeriesApi<"Line"> | ISeriesApi<"Area">>>(new Map());
  // First timestamp of the data set the view was last fitted to; a new data
  // set (market or timeframe switch) re-fits, appended live ticks do not.
  const fittedStartRef = useRef<number | null>(null);

  const hasData = Array.isArray(data) && data.length > 0;

  // Initialize Chart (hooks must run on every render, so the container is
  // always mounted and an empty data set only shows an overlay)
  useEffect(() => {
    if (!chartContainerRef.current) return;

    const chart = createChart(chartContainerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "#1e293b", style: 1 },
        horzLines: { color: "#1e293b", style: 1 },
      },
      width: chartContainerRef.current.clientWidth,
      height: height || chartContainerRef.current.clientHeight || 400,
      timeScale: {
        timeVisible: true,
        secondsVisible: true,
        borderColor: "#1e293b",
      },
      rightPriceScale: {
        borderColor: "#1e293b",
        scaleMargins: {
          top: 0.1,
          bottom: 0.1,
        },
      },
      crosshair: {
        vertLine: {
          color: "#64748b",
          labelBackgroundColor: "#64748b",
        },
        horzLine: {
          color: "#64748b",
          labelBackgroundColor: "#64748b",
        },
      },
    });

    chartRef.current = chart;

    const handleResize = () => {
      if (chartContainerRef.current) {
        chart.applyOptions({ width: chartContainerRef.current.clientWidth });
      }
    };

    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
    };
  }, [height]);

  // Re-create Main Series when Chart Type changes
  useEffect(() => {
    if (!chartRef.current) return;

    // Remove old series if exists
    if (mainSeriesRef.current) {
      chartRef.current.removeSeries(mainSeriesRef.current);
      mainSeriesRef.current = null;
    }

    const chart = chartRef.current;

    if (chartType === "Area") {
      mainSeriesRef.current = chart.addSeries(AreaSeries, {
        lineColor: color,
        topColor: color + "40",
        bottomColor: color + "00",
        lineWidth: 2,
        priceFormat: { type: "price", precision: 3, minMove: 0.001 },
      });
    } else {
      // Candle or HeikinAshi (both use CandlestickSeries)
      mainSeriesRef.current = chart.addSeries(CandlestickSeries, {
        upColor: "#22c55e",
        downColor: "#f43f5e",
        borderVisible: false,
        wickUpColor: "#22c55e",
        wickDownColor: "#f43f5e",
        priceFormat: { type: "price", precision: 3, minMove: 0.001 },
      });
    }
  }, [chartType, color]);

  // Update Main Data
  useEffect(() => {
    if (!mainSeriesRef.current || !chartRef.current || !hasData) return;

    // Sort data
    const sortedData = [...data].sort((a, b) => a.time - b.time);

    if (chartType === "Area") {
      // Map to Single Value
      const areaData = sortedData.map(d => ({
        time: d.time as Time,
        value: d.value ?? d.close ?? 0,
      }));
      (mainSeriesRef.current as ISeriesApi<"Area">).setData(areaData);
    } else {
      // Map to OHLC
      const candleData = sortedData.map(d => ({
        time: d.time as Time,
        open: d.open ?? d.value ?? 0,
        high: d.high ?? d.value ?? 0,
        low: d.low ?? d.value ?? 0,
        close: d.close ?? d.value ?? 0,
      }));
      (mainSeriesRef.current as ISeriesApi<"Candlestick">).setData(candleData);
    }

    // Fit the view once per data set rather than on every live tick
    const start = sortedData[0].time;
    if (fittedStartRef.current !== start) {
      chartRef.current.timeScale().fitContent();
      fittedStartRef.current = start;
    }
  }, [data, chartType, hasData]);

  // Sync indicator series with `indicators`, computing them from `close ?? value`.
  useEffect(() => {
    if (!chartRef.current || !hasData) return;

    const chart = chartRef.current;
    const activeIds = new Set(indicators.map(i => i.id));
    const currentSeriesMap = indicatorSeriesRefs.current;

    // Remove series whose key is not an active indicator id. Bollinger
    // sub-series keys (`${id}-mid` etc.) never match, so they are removed and
    // re-created on every run of this effect.
    for (const [id, series] of currentSeriesMap.entries()) {
      if (!activeIds.has(id)) {
        chart.removeSeries(series);
        currentSeriesMap.delete(id);
      }
    }

    // Prepare price data array (use Close or Value)
    const prices = data.map(d => d.close ?? d.value ?? 0);
    const times = data.map(d => d.time as Time);

    // Compute each indicator and create or update its series. Leading
    // warm-up values (null) are dropped; `v || NaN` also drops exact zeros.
    indicators.forEach(ind => {
      let seriesData: { time: Time; value: number }[] = [];

      if (ind.type === "SMA") {
        const sma = calculateSMA(prices, ind.period);
        seriesData = sma.map((v, i) => ({ time: times[i], value: v || NaN })).filter(d => !isNaN(d.value));
      } else if (ind.type === "EMA") {
        const ema = calculateEMA(prices, ind.period);
        seriesData = ema.map((v, i) => ({ time: times[i], value: v || NaN })).filter(d => !isNaN(d.value));
      }
      // RSI: own price scale pinned to the bottom 20% of the pane.
      else if (ind.type === "RSI") {
        const rsi = calculateRSI(prices, ind.period);
        seriesData = rsi.map((v, i) => ({ time: times[i], value: v || NaN })).filter(d => !isNaN(d.value));
        let series = currentSeriesMap.get(ind.id) as ISeriesApi<"Line">;
        if (!series) {
          series = chart.addSeries(LineSeries, {
            color: ind.color,
            lineWidth: 2,
            title: "RSI",
            priceScaleId: "rsi",
          });
          chart.priceScale("rsi").applyOptions({
            scaleMargins: { top: 0.8, bottom: 0 },
            borderVisible: false,
          });
          chart.priceScale("right").applyOptions({
            scaleMargins: { top: 0.1, bottom: 0.25 },
          });
          currentSeriesMap.set(ind.id, series);
        }
        series.setData(seriesData as any);
        return;
      } else if (ind.type === "BollingerBands") {
        const { upper, middle, lower } = calculateBollingerBands(prices, ind.period, ind.stdDev || 2);
        const updateLine = (suffix: string, values: (number | null)[], opacity: string = "") => {
          const subId = `${ind.id}-${suffix}`;
          let series = currentSeriesMap.get(subId) as ISeriesApi<"Line">;
          if (!series) {
            series = chart.addSeries(LineSeries, {
              color: ind.color + opacity,
              lineWidth: 1,
              title: `${ind.type} ${suffix}`,
              lastValueVisible: false,
              priceLineVisible: false,
            });
            currentSeriesMap.set(subId, series);
          }
          const d = values.map((v, i) => ({ time: times[i], value: v || NaN })).filter(item => !isNaN(item.value));
          series.setData(d as any);
        };
        updateLine("mid", middle);
        updateLine("upper", upper, "80");
        updateLine("lower", lower, "80");
        return;
      }

      // Default line series (SMA/EMA)
      let series = currentSeriesMap.get(ind.id) as ISeriesApi<"Line">;
      if (!series) {
        series = chart.addSeries(LineSeries, {
          color: ind.color,
          lineWidth: 2,
          title: `${ind.type} (${ind.period})`,
        });
        currentSeriesMap.set(ind.id, series);
      }
      series.setData(seriesData as any);
    });

    // RSI cleanup margin
    const hasRSI = indicators.some(i => i.type === "RSI");
    if (!hasRSI) {
      chart.priceScale("right").applyOptions({
        scaleMargins: { top: 0.1, bottom: 0.1 },
      });
    }

  }, [data, indicators, hasData]);

  return (
    <div className="relative w-full h-full min-h-[300px]">
      <div ref={chartContainerRef} className="w-full h-full min-h-[300px]" />
      {!hasData && (
        <div className="absolute inset-0 flex items-center justify-center text-slate-500 pointer-events-none">
          Loading chart data...
        </div>
      )}
    </div>
  );
}
