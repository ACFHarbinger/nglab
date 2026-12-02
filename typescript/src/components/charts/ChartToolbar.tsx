/**
 * @module components/charts/ChartToolbar
 * @description Floating toolbar for picking the chart style and candle
 * timeframe of the terminal price chart.
 */
import { useState } from "react";
import clsx from "clsx";
import { ChevronDown, BarChart2, Hash, Clock } from "lucide-react";

/**
 * How the main price series is drawn.
 * - `"Area"`: single-value area/line series.
 * - `"Candle"`: OHLC candlesticks.
 * - `"HeikinAshi"`: Heikin-Ashi candles. The toolbar only records the
 *   choice; the caller must transform the OHLC data (see
 *   `calculateHeikinAshi` in `TerminalLayout`), since `TerminalChart` draws
 *   it with the same candlestick series as `"Candle"`.
 */
export type ChartType = "Area" | "Candle" | "HeikinAshi";
/** Candle interval: one bar per minute, 5/15 minutes, 1/4 hours or 1 day. */
export type Timeframe = "1m" | "5m" | "15m" | "1h" | "4h" | "1d";

/**
 * Props for {@link ChartToolbar}. The toolbar is fully controlled: it keeps no
 * selection state of its own.
 */
interface ChartToolbarProps {
    /** Currently selected chart style. */
    chartType: ChartType;
    /** Called with the new style when the user picks one. */
    setChartType: (t: ChartType) => void;
    /** Currently selected timeframe. */
    timeframe: Timeframe;
    /** Called with the new timeframe when the user picks one. */
    setTimeframe: (t: Timeframe) => void;
}

/**
 * Controlled toolbar with two dropdowns: chart style (Area, Candles,
 * Heikin Ashi) and timeframe (1m to 1D).
 *
 * It is absolutely positioned (top-center, `z-10`), so render it inside a
 * `relative` container that also holds the chart.
 *
 * @param props - Selected values and change callbacks (see `ChartToolbarProps`).
 *
 * @example
 * ```tsx
 * const [chartType, setChartType] = useState<ChartType>("Area");
 * const [timeframe, setTimeframe] = useState<Timeframe>("1m");
 *
 * <div className="relative h-96">
 *   <ChartToolbar
 *     chartType={chartType}
 *     setChartType={setChartType}
 *     timeframe={timeframe}
 *     setTimeframe={setTimeframe}
 *   />
 *   <TerminalChart data={points} chartType={chartType} />
 * </div>
 * ```
 */
export function ChartToolbar({ chartType, setChartType, timeframe, setTimeframe }: ChartToolbarProps) {
    return (
        <div className="flex items-center gap-2 p-1.5 bg-slate-900/80 backdrop-blur rounded border border-slate-800 absolute top-2 left-1/2 -translate-x-1/2 z-10 shadow-lg">
            <Dropdown
                value={chartType}
                onChange={(v: string) => setChartType(v as ChartType)}
                options={[
                    { value: "Area", label: "Area", icon: BarChart2 },
                    { value: "Candle", label: "Candles", icon: BarChart2 },
                    { value: "HeikinAshi", label: "Heikin Ashi", icon: Hash },
                ]}
            />

            <div className="w-px h-4 bg-slate-700" />

            <Dropdown
                value={timeframe}
                onChange={(v: string) => setTimeframe(v as Timeframe)}
                options={[
                    { value: "1m", label: "1m" },
                    { value: "5m", label: "5m" },
                    { value: "15m", label: "15m" },
                    { value: "1h", label: "1H" },
                    { value: "4h", label: "4H" },
                    { value: "1d", label: "1D" },
                ]}
                icon={Clock}
            />
        </div>
    );
}

/**
 * Minimal dropdown used by {@link ChartToolbar}.
 *
 * Props (untyped): `value` (selected option value), `onChange(value)`,
 * `options` (`{ value, label, icon? }[]`), and an optional lucide `icon`
 * shown before the label. The menu closes 200 ms after the button loses
 * focus, which leaves time for an option click to register.
 */
function Dropdown({ value, onChange, options, icon: Icon }: any) {
    const [isOpen, setIsOpen] = useState(false);

    return (
        <div className="relative group">
            <button
                onClick={() => setIsOpen(!isOpen)}
                onBlur={() => setTimeout(() => setIsOpen(false), 200)}
                className="flex items-center gap-1.5 px-2 py-1 hover:bg-slate-800 rounded text-xs font-medium text-slate-300 transition-colors"
            >
                {Icon && <Icon size={14} className="text-slate-500" />}
                <span>{options.find((o: any) => o.value === value)?.label || value}</span>
                <ChevronDown size={12} className="text-slate-600" />
            </button>

            {isOpen && (
                <div className="absolute top-full left-0 mt-1 w-32 bg-slate-900 border border-slate-700 rounded shadow-xl overflow-hidden z-20 animate-in fade-in zoom-in-95 duration-100">
                    {options.map((opt: any) => (
                        <button
                            key={opt.value}
                            onClick={() => {
                                onChange(opt.value);
                                setIsOpen(false);
                            }}
                            className={clsx(
                                "w-full text-left px-3 py-2 text-xs hover:bg-slate-800 flex items-center gap-2",
                                value === opt.value ? "text-indigo-400 font-semibold" : "text-slate-400"
                            )}
                        >
                            {opt.icon && <opt.icon size={12} />}
                            {opt.label}
                        </button>
                    ))}
                </div>
            )}
        </div>
    )
}
