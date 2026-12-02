/**
 * @module components/charts/IndicatorOverlay
 * @description Floating "Indicators" menu for adding and removing technical
 * indicator overlays (SMA, EMA, Bollinger Bands, RSI) on a price chart.
 */
import { useState } from "react";
import { Settings, X, Plus } from "lucide-react";

/**
 * Supported technical indicators. Their math lives in
 * `src/utils/indicators.ts`; `TerminalChart` renders them.
 */
export type IndicatorType = "SMA" | "EMA" | "BollingerBands" | "RSI";

/**
 * Configuration of one indicator instance drawn on the chart.
 */
export interface IndicatorConfig {
    /** Unique instance ID (the terminal assigns one with `nanoid()`). */
    id: string;
    /** Which indicator to compute. */
    type: IndicatorType;
    /** Look-back window in bars (the menu defaults to 14 for RSI, 20 otherwise). */
    period: number;
    /** Line color as a 6-digit hex string such as `#f59e0b` (alpha suffixes are appended to it). */
    color: string;
    /** Band width in standard deviations; Bollinger Bands only (default 2). */
    stdDev?: number; // For Bollinger Bands
}

/**
 * Props for {@link IndicatorOverlay}. The list of indicators is owned by
 * the parent; the overlay only reports user intent through callbacks.
 */
interface IndicatorOverlayProps {
    /** Indicators currently drawn on the chart. */
    activeIndicators: IndicatorConfig[];
    /** Called with a default config (no `id`) when the user adds an indicator. */
    onAddIndicator: (config: Omit<IndicatorConfig, "id">) => void;
    /** Called with the instance ID when the user removes an indicator. */
    onRemoveIndicator: (id: string) => void;
    /**
     * Reserved for editing an indicator's period or color. Required by the
     * type but not called yet: the overlay has no edit controls.
     */
    onUpdateIndicator: (id: string, updates: Partial<IndicatorConfig>) => void;
}

/** Indicators offered in the "Add New" grid, with their default colors. */
const AVAILABLE_INDICATORS: { type: IndicatorType; label: string; defaultColor: string }[] = [
    { type: "SMA", label: "Simple Moving Average", defaultColor: "#f59e0b" },
    { type: "EMA", label: "Exponential Moving Average", defaultColor: "#3b82f6" },
    { type: "BollingerBands", label: "Bollinger Bands", defaultColor: "#8b5cf6" },
    { type: "RSI", label: "Relative Strength Index", defaultColor: "#ec4899" },
];

/**
 * Collapsible indicator manager rendered over the top-left corner of a chart.
 *
 * Shows a button with the active-indicator count; opening it lists the
 * active indicators (hover to reveal the remove button) and a grid of
 * indicator types to add with default parameters. It is absolutely
 * positioned, so place it in a `relative` container with the chart.
 *
 * @param props - Active indicators and add/remove callbacks (see `IndicatorOverlayProps`).
 *
 * @example
 * ```tsx
 * const [indicators, setIndicators] = useState<IndicatorConfig[]>([]);
 *
 * <div className="relative h-96">
 *   <IndicatorOverlay
 *     activeIndicators={indicators}
 *     onAddIndicator={(cfg) => setIndicators((xs) => [...xs, { ...cfg, id: nanoid() }])}
 *     onRemoveIndicator={(id) => setIndicators((xs) => xs.filter((x) => x.id !== id))}
 *     onUpdateIndicator={(id, patch) =>
 *       setIndicators((xs) => xs.map((x) => (x.id === id ? { ...x, ...patch } : x)))
 *     }
 *   />
 *   <TerminalChart data={points} indicators={indicators} />
 * </div>
 * ```
 */
export function IndicatorOverlay({
    activeIndicators,
    onAddIndicator,
    onRemoveIndicator,
}: IndicatorOverlayProps) {
    const [isOpen, setIsOpen] = useState(false);

    return (
        <div className="absolute top-2 left-2 z-10 font-sans">
            <button
                onClick={() => setIsOpen(!isOpen)}
                className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-800/90 hover:bg-slate-700/90 backdrop-blur border border-slate-700 rounded text-xs font-medium text-slate-300 transition-colors"
            >
                <Settings size={14} />
                Indicators
                {activeIndicators.length > 0 && (
                    <span className="bg-indigo-500 text-white text-[10px] px-1.5 rounded-full ml-1">
                        {activeIndicators.length}
                    </span>
                )}
            </button>

            {isOpen && (
                <div className="absolute top-full left-0 mt-2 w-72 bg-slate-900 border border-slate-700 rounded-lg shadow-xl overflow-hidden animate-in fade-in zoom-in-95 duration-200">
                    <div className="p-3 border-b border-slate-800 flex justify-between items-center">
                        <span className="text-xs font-bold text-slate-200 uppercase tracking-wider">
                            Active Indicators
                        </span>
                        <button onClick={() => setIsOpen(false)} className="text-slate-500 hover:text-white">
                            <X size={14} />
                        </button>
                    </div>

                    <div className="p-2 space-y-2 max-h-60 overflow-y-auto">
                        {activeIndicators.length === 0 && (
                            <div className="text-xs text-slate-500 text-center py-4">
                                No active indicators
                            </div>
                        )}

                        {activeIndicators.map((ind) => (
                            <div key={ind.id} className="bg-slate-800/50 rounded border border-slate-700/50 p-2 flex items-center justify-between group">
                                <div className="flex items-center gap-2">
                                    <div
                                        className="w-2 h-2 rounded-full"
                                        style={{ backgroundColor: ind.color }}
                                    />
                                    <div className="flex flex-col">
                                        <span className="text-xs font-medium text-slate-300">
                                            {ind.type} {ind.type === "BollingerBands" ? `(${ind.period}, ${ind.stdDev})` : `(${ind.period})`}
                                        </span>
                                    </div>
                                </div>
                                <button
                                    onClick={() => onRemoveIndicator(ind.id)}
                                    className="text-slate-500 opacity-0 group-hover:opacity-100 hover:text-rose-400 transition-all p-1"
                                >
                                    <X size={12} />
                                </button>
                            </div>
                        ))}
                    </div>

                    <div className="p-2 bg-slate-950/50 border-t border-slate-800">
                        <div className="text-[10px] text-slate-500 font-bold mb-2 px-1 uppercase">Add New</div>
                        <div className="grid grid-cols-2 gap-1">
                            {AVAILABLE_INDICATORS.map((opt) => (
                                <button
                                    key={opt.type}
                                    onClick={() => onAddIndicator({
                                        type: opt.type,
                                        period: opt.type === "RSI" ? 14 : 20,
                                        color: opt.defaultColor,
                                        stdDev: opt.type === "BollingerBands" ? 2 : undefined,
                                    })}
                                    className="text-left px-2 py-1.5 hover:bg-slate-800 rounded text-xs text-slate-400 hover:text-indigo-300 transition-colors flex items-center gap-1.5"
                                >
                                    <Plus size={10} />
                                    {opt.type}
                                </button>
                            ))}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
