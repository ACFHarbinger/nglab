/**
 * @module components/scenarios/ScenarioBuilder
 * @description Form for stress-testing a single-asset position. Runs the
 * Rust scenario engine through the `run_scenario` Tauri command and renders
 * the result with `ScenarioDashboard`.
 */
import React, { useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, Play, RefreshCw, Zap } from 'lucide-react';
import { ScenarioDashboard } from './ScenarioDashboard';
import { ScenarioKind, ScenarioParams, ScenarioResult } from './types';

/** Editable starting values per asset; the user overrides them in the form. */
const ASSET_DEFAULTS: Record<string, { spot: string; volatility: string }> = {
    BTC: { spot: '100000', volatility: '60' },
    ETH: { spot: '4000', volatility: '75' },
    SOL: { spot: '200', volatility: '90' },
};

const inputClass =
    'bg-slate-800 border border-slate-700 rounded p-2 text-white outline-none focus:border-blue-500 font-mono text-sm';

export const ScenarioBuilder: React.FC = () => {
    const [shockMagnitude, setShockMagnitude] = useState(0);
    const [volSpike, setVolSpike] = useState(0);
    const [severity, setSeverity] = useState(1);
    const [selectedAsset, setSelectedAsset] = useState('BTC');
    const [spot, setSpot] = useState(ASSET_DEFAULTS.BTC.spot);
    const [volatility, setVolatility] = useState(ASSET_DEFAULTS.BTC.volatility);
    const [position, setPosition] = useState('1');

    const [result, setResult] = useState<ScenarioResult | null>(null);
    const [isRunning, setIsRunning] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const spotValue = parseFloat(spot);
    const volValue = parseFloat(volatility);
    const positionValue = parseFloat(position);
    const inputsValid =
        Number.isFinite(spotValue) && spotValue > 0 &&
        Number.isFinite(volValue) && volValue > 0 &&
        Number.isFinite(positionValue);

    const handleAssetChange = (asset: string) => {
        setSelectedAsset(asset);
        setSpot(ASSET_DEFAULTS[asset].spot);
        setVolatility(ASSET_DEFAULTS[asset].volatility);
    };

    const runScenario = async (kind: ScenarioKind) => {
        if (!inputsValid) return;
        const params: ScenarioParams = {
            asset: selectedAsset,
            kind,
            spot: spotValue,
            volatility_pct: volValue,
            position: positionValue,
            ...(kind === 'shock'
                ? { price_shock_pct: shockMagnitude, vol_spike_pct: volSpike }
                : { severity }),
        };
        setIsRunning(true);
        setError(null);
        try {
            const res = await invoke<ScenarioResult>('run_scenario', { params });
            setResult(res);
        } catch (e) {
            setResult(null);
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setIsRunning(false);
        }
    };

    return (
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(280px,360px)_1fr] gap-4 h-full">
            <div className="flex flex-col bg-slate-900 text-slate-200 p-4 rounded-lg">
                <h2 className="text-xl font-bold text-white mb-6 flex items-center gap-2">
                    <Zap size={24} className="text-yellow-400" />
                    Scenario Builder
                </h2>

                <div className="flex flex-col gap-6">
                    {/* Asset Selection */}
                    <div className="flex flex-col gap-2">
                        <label htmlFor="scenario-asset" className="text-sm text-slate-400 font-bold">Target Asset</label>
                        <select
                            id="scenario-asset"
                            className="bg-slate-800 border border-slate-700 rounded p-2 text-white outline-none focus:border-blue-500"
                            value={selectedAsset}
                            onChange={(e) => handleAssetChange(e.target.value)}
                        >
                            {Object.keys(ASSET_DEFAULTS).map((asset) => (
                                <option key={asset} value={asset}>{asset}</option>
                            ))}
                        </select>
                    </div>

                    {/* Position & starting market state */}
                    <div className="grid grid-cols-3 gap-2">
                        <div className="flex flex-col gap-1">
                            <label htmlFor="scenario-spot" className="text-xs text-slate-400 font-bold">Spot ($)</label>
                            <input
                                id="scenario-spot"
                                type="number"
                                min="0"
                                value={spot}
                                onChange={(e) => setSpot(e.target.value)}
                                className={inputClass}
                            />
                        </div>
                        <div className="flex flex-col gap-1">
                            <label htmlFor="scenario-vol" className="text-xs text-slate-400 font-bold">Vol (%)</label>
                            <input
                                id="scenario-vol"
                                type="number"
                                min="0"
                                value={volatility}
                                onChange={(e) => setVolatility(e.target.value)}
                                className={inputClass}
                            />
                        </div>
                        <div className="flex flex-col gap-1">
                            <label htmlFor="scenario-position" className="text-xs text-slate-400 font-bold">Position</label>
                            <input
                                id="scenario-position"
                                type="number"
                                value={position}
                                onChange={(e) => setPosition(e.target.value)}
                                className={inputClass}
                            />
                        </div>
                    </div>

                    {/* Price Shock Slider */}
                    <div className="flex flex-col gap-2">
                        <div className="flex justify-between">
                            <label htmlFor="scenario-shock" className="text-sm text-slate-400 font-bold">Price Shock</label>
                            <span className={shockMagnitude > 0 ? "text-green-400" : shockMagnitude < 0 ? "text-red-400" : "text-slate-400"}>
                                {shockMagnitude > 0 ? '+' : ''}{shockMagnitude}%
                            </span>
                        </div>
                        <input
                            id="scenario-shock"
                            type="range"
                            min="-50"
                            max="50"
                            step="1"
                            value={shockMagnitude}
                            onChange={(e) => setShockMagnitude(parseInt(e.target.value))}
                            className="w-full accent-blue-500"
                        />
                        <div className="flex justify-between text-xs text-slate-600 px-1">
                            <span>-50%</span>
                            <span>0%</span>
                            <span>+50%</span>
                        </div>
                    </div>

                    {/* Volatility Spike Input */}
                    <div className="flex flex-col gap-2">
                        <div className="flex justify-between">
                            <label htmlFor="scenario-vol-spike" className="text-sm text-slate-400 font-bold">Volatility Spike (Abs)</label>
                            <span className="text-yellow-400">+{volSpike}%</span>
                        </div>
                        <input
                            id="scenario-vol-spike"
                            type="range"
                            min="0"
                            max="100"
                            step="5"
                            value={volSpike}
                            onChange={(e) => setVolSpike(parseInt(e.target.value))}
                            className="w-full accent-yellow-500"
                        />
                    </div>

                    {/* Crash Severity */}
                    <div className="flex flex-col gap-2">
                        <div className="flex justify-between">
                            <label htmlFor="scenario-severity" className="text-sm text-slate-400 font-bold">Crash Severity</label>
                            <span className="text-red-400">x{severity.toFixed(1)}</span>
                        </div>
                        <input
                            id="scenario-severity"
                            type="range"
                            min="0.5"
                            max="5"
                            step="0.5"
                            value={severity}
                            onChange={(e) => setSeverity(parseFloat(e.target.value))}
                            className="w-full accent-red-500"
                        />
                        <span className="text-xs text-slate-600">x1.0 = -10% price and +20 vol points</span>
                    </div>

                    {/* Actions */}
                    <div className="grid grid-cols-2 gap-4 mt-2">
                        <button
                            onClick={() => runScenario('shock')}
                            disabled={isRunning || !inputsValid}
                            className="flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-white p-3 rounded font-bold transition"
                        >
                            <Play size={18} /> Apply Shock
                        </button>
                        <button
                            onClick={() => runScenario('crash')}
                            disabled={isRunning || !inputsValid}
                            className="flex items-center justify-center gap-2 bg-red-600/20 hover:bg-red-600/40 disabled:opacity-50 disabled:cursor-not-allowed text-red-400 border border-red-900 p-3 rounded font-bold transition"
                        >
                            <AlertTriangle size={18} /> Simulate Crash
                        </button>
                        <button
                            onClick={() => { setShockMagnitude(0); setVolSpike(0); setSeverity(1); }}
                            className="col-span-2 flex items-center justify-center gap-2 bg-slate-800 hover:bg-slate-700 text-slate-400 p-2 rounded transition text-sm"
                        >
                            <RefreshCw size={14} /> Reset
                        </button>
                    </div>
                    {!inputsValid && (
                        <p className="text-xs text-rose-400">Spot and volatility must be positive numbers, and position a number.</p>
                    )}
                </div>
            </div>

            <ScenarioDashboard result={result} isRunning={isRunning} error={error} />
        </div>
    );
};
