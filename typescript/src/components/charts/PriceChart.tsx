/**
 * @module components/charts/PriceChart
 * @description Line chart of simulated mid-price and portfolio value over
 * simulation steps (rendered on the Simulation tab).
 */
import {
  createChart,
  ColorType,
  IChartApi,
  ISeriesApi,
  LineSeries,
} from "lightweight-charts";
import { useEffect, useRef } from "react";
import { ArenaUpdate } from "../../hooks/useArena";

/**
 * Props for the PriceChart component.
 */
interface PriceChartProps {
  /**
   * Arena updates in chronological order, typically `history` from
   * `useArena()`. `step` is used as the time coordinate, `price` feeds the
   * price line and `portfolio_value` the portfolio line.
   */
  data: ArenaUpdate[];
}

/**
 * Two-line simulation chart built on TradingView's Lightweight Charts:
 * mid-price (green, right price scale) and portfolio value (blue, separate
 * left price scale), both plotted against the simulation step.
 *
 * The chart is created once on mount at a fixed 400 px height and at the
 * container's width at that moment; it does not track later resizes.
 * Series data is replaced (`setData`) whenever `data.length` changes, so
 * pass a growing array of updates.
 *
 * @param props - The arena updates to plot (see `PriceChartProps`).
 *
 * @example
 * ```tsx
 * const { history } = useArena();
 * <PriceChart data={history} />
 * ```
 */
export function PriceChart({ data }: PriceChartProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const priceSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const portfolioSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);

  useEffect(() => {
    if (!chartContainerRef.current) return;

    /**
     * Initialize the Lightweight Chart instance.
     */
    const chart = createChart(chartContainerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "#1a1a1a" },
        textColor: "#d1d5db",
      },
      grid: {
        vertLines: { color: "#333" },
        horzLines: { color: "#333" },
      },
      width: chartContainerRef.current.clientWidth,
      height: 400,
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
      },
    });

    /**
     * The green line series representing market mid-price.
     */
    const priceSeries = chart.addSeries(LineSeries, {
      color: "#22c55e",
      lineWidth: 2,
      title: "Price",
    });

    /**
     * The blue line series representing portfolio account value.
     * Rendered on a separate left-side price scale for better visibility.
     */
    const portfolioSeries = chart.addSeries(LineSeries, {
      color: "#3b82f6",
      lineWidth: 2,
      title: "Portfolio",
      priceScaleId: "left", // Use separate scale
    });

    chartRef.current = chart;
    priceSeriesRef.current = priceSeries;
    portfolioSeriesRef.current = portfolioSeries;

    return () => {
      chart.remove();
    };
  }, []);

  // Update data. Keyed on `data.length` only, so a same-length array with
  // new contents (for example a capped rolling window) does not redraw.
  useEffect(() => {
    if (!priceSeriesRef.current || !portfolioSeriesRef.current) return;

    // Map data to chart format
    const priceData = data.map((d) => ({
      time: d.step as any,
      value: d.price,
    }));
    const portfolioData = data.map((d) => ({
      time: d.step as any,
      value: d.portfolio_value,
    }));

    priceSeriesRef.current.setData(priceData);
    portfolioSeriesRef.current.setData(portfolioData);
  }, [data.length]);

  return <div ref={chartContainerRef} className="w-full h-[400px]" />;
}
