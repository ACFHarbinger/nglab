/**
 * @module components/scenarios/ScenarioDashboard
 * @description Renders the result of the `run_scenario` command: P&L impact,
 * VaR / CVaR before and after the stress, ATM call Greeks and the simulated
 * price distribution.
 */
import React from 'react';
import { AlertTriangle, BarChart2, ShieldAlert, TrendingDown } from 'lucide-react';
import clsx from 'clsx';
import { CallGreeks, ScenarioResult } from './types';

interface ScenarioDashboardProps {
    /** Latest scenario result. */
    result?: ScenarioResult | null;
    /** Whether a scenario is currently running. */
    isRunning?: boolean;
    /** Error message of the last run, if it failed. */
    error?: string | null;
}

const usd = new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 2,
});

/** Formats a signed amount as "+$1,234.56" / "-$1,234.56". */
function signedUsd(value: number): string {
    const sign = value > 0 ? '+' : value < 0 ? '-' : '';
    return `${sign}${usd.format(Math.abs(value))}`;
}

/** Formats a risk figure where positive means a loss. */
function lossUsd(value: number): string {
    return signedUsd(-value);
}

function Metric({
    label,
    before,
    after,
    tone = 'neutral',
    icon,
}: {
    label: string;
    before: string;
    after: string;
    tone?: 'neutral' | 'risk';
    icon?: React.ReactNode;
}) {
    return (
        <div
            className={clsx(
                'p-4 rounded border',
                tone === 'risk' ? 'bg-red-900/20 border-red-900/50' : 'bg-slate-800 border-slate-700',
            )}
        >
            <div
                className={clsx(
                    'text-xs uppercase font-bold mb-1 flex items-center gap-1',
                    tone === 'risk' ? 'text-red-300' : 'text-slate-400',
                )}
            >
                {icon} {label}
            </div>
            <div className={clsx('text-xl font-mono', tone === 'risk' ? 'text-red-400' : 'text-white')}>{after}</div>
            <div className="text-xs text-slate-500">before: {before}</div>
        </div>
    );
}

export const ScenarioDashboard: React.FC<ScenarioDashboardProps> = ({ result, isRunning, error }) => {
    if (isRunning) {
        return (
            <div
                role="status"
                className="flex flex-col h-full items-center justify-center text-blue-400 bg-slate-900 rounded-lg p-8"
            >
                <div className="w-12 h-12 border-4 border-blue-600 border-t-transparent rounded-full animate-spin mb-4"></div>
                <p>Running scenario and Monte Carlo simulation...</p>
            </div>
        );
    }

    if (error) {
        return (
            <div
                role="alert"
                className="flex items-start gap-2 bg-rose-500/10 border border-rose-500/30 text-rose-300 rounded-lg p-4 text-sm"
            >
                <AlertTriangle size={16} className="mt-0.5 shrink-0" />
                <div>
                    <p className="font-bold">Scenario failed</p>
                    <p className="text-rose-300/80 break-words">{error}</p>
                </div>
            </div>
        );
    }

    if (!result) {
        return (
            <div className="flex flex-col h-full items-center justify-center text-slate-500 bg-slate-900 rounded-lg p-8 border border-slate-800 border-dashed">
                <BarChart2 size={48} className="mb-4 text-slate-700" />
                <p>No simulation results available.</p>
                <p className="text-sm">Run a scenario to see risk metrics.</p>
            </div>
        );
    }

    const { base, stressed } = result;
    const maxCount = Math.max(1, ...result.histogram.map((b) => b.count));
    const firstBin = result.histogram[0];
    const lastBin = result.histogram[result.histogram.length - 1];
    const greekRows: { label: string; greeks: CallGreeks }[] = [
        { label: 'Before', greeks: base.atm_call },
        { label: 'After', greeks: stressed.atm_call },
    ];

    return (
        <div className="flex flex-col gap-4 bg-slate-900 p-4 rounded-lg">
            <h2 className="text-xl font-bold text-white">
                Scenario Impact: {result.asset} {result.kind === 'crash' ? 'Crash' : 'Shock'}
            </h2>

            {/* P&L impact */}
            <div
                className={clsx(
                    'p-4 rounded border',
                    result.pnl_impact < 0 ? 'bg-red-900/20 border-red-900/50' : 'bg-emerald-900/20 border-emerald-900/50',
                )}
            >
                <div className="text-slate-400 text-xs uppercase font-bold mb-1">P&L Impact</div>
                <div
                    data-testid="scenario-pnl"
                    className={clsx(
                        'text-2xl font-mono',
                        result.pnl_impact < 0 ? 'text-red-400' : 'text-emerald-400',
                    )}
                >
                    {signedUsd(result.pnl_impact)}{' '}
                    <span className="text-sm">
                        ({result.pnl_impact_pct > 0 ? '+' : ''}
                        {result.pnl_impact_pct.toFixed(2)}%)
                    </span>
                </div>
                <div className="text-xs text-slate-500">
                    Position {result.position} {result.asset}, marked from {usd.format(base.spot)} to{' '}
                    {usd.format(stressed.spot)}
                </div>
            </div>

            {/* Key metrics, before vs after */}
            <div className="grid grid-cols-2 xl:grid-cols-4 gap-4">
                <Metric label="Spot" before={usd.format(base.spot)} after={usd.format(stressed.spot)} />
                <Metric
                    label="Volatility"
                    before={`${base.volatility_pct.toFixed(1)}%`}
                    after={`${stressed.volatility_pct.toFixed(1)}%`}
                />
                <Metric
                    label="VaR (95%)"
                    tone="risk"
                    icon={<ShieldAlert size={12} />}
                    before={lossUsd(base.var_95)}
                    after={lossUsd(stressed.var_95)}
                />
                <Metric
                    label="CVaR (95%)"
                    tone="risk"
                    icon={<TrendingDown size={12} />}
                    before={lossUsd(base.cvar_95)}
                    after={lossUsd(stressed.cvar_95)}
                />
            </div>
            <p className="text-xs text-slate-500">
                Risk over {result.horizon_days} days from {result.num_simulations.toLocaleString('en-US')} Monte Carlo
                paths per state; the stressed figures start from the post-scenario price. Expected price after the
                stress: {usd.format(stressed.expected_price)} (std {usd.format(stressed.price_std)}).
            </p>

            {/* ATM call Greeks */}
            <div className="bg-slate-800 rounded border border-slate-700 p-4">
                <div className="text-slate-400 text-xs uppercase font-bold mb-2">
                    30-day ATM Call Greeks (strike {usd.format(base.spot)})
                </div>
                <table className="w-full text-sm font-mono">
                    <thead>
                        <tr className="text-slate-500 text-xs">
                            <th className="text-left font-normal"></th>
                            <th className="text-right font-normal">Delta</th>
                            <th className="text-right font-normal">Gamma</th>
                            <th className="text-right font-normal">Vega</th>
                        </tr>
                    </thead>
                    <tbody>
                        {greekRows.map(({ label, greeks }) => (
                            <tr key={label} className="text-slate-200">
                                <td className="text-slate-400">{label}</td>
                                <td className="text-right">{greeks.delta.toFixed(3)}</td>
                                <td className="text-right">{greeks.gamma.toExponential(2)}</td>
                                <td className="text-right">{greeks.vega.toFixed(2)}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            {/* Simulated price distribution */}
            {result.histogram.length > 0 && (
                <div className="bg-slate-800 rounded border border-slate-700 p-4">
                    <div className="text-slate-400 text-xs uppercase font-bold mb-2">
                        Simulated {result.asset} price in {result.horizon_days} days (after stress)
                    </div>
                    <div className="w-full h-32 flex items-end gap-0.5" data-testid="scenario-histogram">
                        {result.histogram.map((bin, i) => (
                            <div
                                key={i}
                                title={`${usd.format(bin.lower)} to ${usd.format(bin.upper)}: ${bin.count} paths`}
                                style={{ height: `${(bin.count / maxCount) * 100}%` }}
                                className={clsx(
                                    'flex-1 rounded-t',
                                    bin.upper <= stressed.spot ? 'bg-rose-500/70' : 'bg-blue-500/70',
                                )}
                            ></div>
                        ))}
                    </div>
                    <div className="flex justify-between text-xs text-slate-500 mt-1 font-mono">
                        <span>{usd.format(firstBin.lower)}</span>
                        <span>{usd.format(lastBin.upper)}</span>
                    </div>
                </div>
            )}
        </div>
    );
};
