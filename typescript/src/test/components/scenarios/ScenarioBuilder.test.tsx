import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { ScenarioBuilder } from "../../../components/scenarios/ScenarioBuilder";
import { ScenarioResult } from "../../../components/scenarios/types";
import { invoke } from "@tauri-apps/api/core";

const mockInvoke = invoke as unknown as ReturnType<typeof vi.fn>;

const result: ScenarioResult = {
    asset: "BTC",
    kind: "shock",
    position: 2,
    pnl_impact: -40000,
    pnl_impact_pct: -20,
    base: {
        spot: 100000,
        volatility_pct: 60,
        expected_price: 100100,
        price_std: 9000,
        var_95: 31000,
        cvar_95: 39000,
        atm_call: { delta: 0.54, gamma: 0.00001, vega: 11400 },
    },
    stressed: {
        spot: 80000,
        volatility_pct: 90,
        expected_price: 80050,
        price_std: 12000,
        var_95: 36500,
        cvar_95: 45200,
        atm_call: { delta: 0.21, gamma: 0.000012, vega: 8100 },
    },
    horizon_days: 10,
    num_simulations: 2000,
    histogram: [
        { lower: 60000, upper: 70000, count: 100 },
        { lower: 70000, upper: 80000, count: 900 },
        { lower: 80000, upper: 90000, count: 800 },
        { lower: 90000, upper: 100000, count: 200 },
    ],
};

function deferred<T>() {
    let resolve!: (v: T) => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

describe("ScenarioBuilder", () => {
    beforeEach(() => {
        vi.clearAllMocks();
    });

    it("sends the shock scenario to run_scenario with percent inputs", async () => {
        mockInvoke.mockResolvedValue(result);
        render(<ScenarioBuilder />);

        fireEvent.change(screen.getByLabelText("Position"), { target: { value: "2" } });
        fireEvent.change(screen.getByLabelText("Price Shock"), { target: { value: "-20" } });
        fireEvent.change(screen.getByLabelText("Volatility Spike (Abs)"), { target: { value: "30" } });
        fireEvent.click(screen.getByText("Apply Shock"));

        await waitFor(() => {
            expect(mockInvoke).toHaveBeenCalledWith("run_scenario", {
                params: {
                    asset: "BTC",
                    kind: "shock",
                    spot: 100000,
                    volatility_pct: 60,
                    position: 2,
                    price_shock_pct: -20,
                    vol_spike_pct: 30,
                },
            });
        });
    });

    it("sends the crash scenario with its severity for the selected asset", async () => {
        mockInvoke.mockResolvedValue({ ...result, asset: "ETH", kind: "crash" });
        render(<ScenarioBuilder />);

        fireEvent.change(screen.getByLabelText("Target Asset"), { target: { value: "ETH" } });
        fireEvent.change(screen.getByLabelText("Crash Severity"), { target: { value: "2.5" } });
        fireEvent.click(screen.getByText("Simulate Crash"));

        await waitFor(() => {
            expect(mockInvoke).toHaveBeenCalledWith("run_scenario", {
                params: {
                    asset: "ETH",
                    kind: "crash",
                    spot: 4000,
                    volatility_pct: 75,
                    position: 1,
                    severity: 2.5,
                },
            });
        });
    });

    it("shows a loading state, then the P&L impact, VaR and distribution", async () => {
        const pending = deferred<ScenarioResult>();
        mockInvoke.mockReturnValue(pending.promise);
        render(<ScenarioBuilder />);

        fireEvent.click(screen.getByText("Apply Shock"));
        expect(await screen.findByRole("status")).toHaveTextContent("Running scenario");
        expect(screen.getByText("Apply Shock").closest("button")).toBeDisabled();

        pending.resolve(result);

        expect(await screen.findByTestId("scenario-pnl")).toHaveTextContent("-$40,000.00");
        expect(screen.getByTestId("scenario-pnl")).toHaveTextContent("(-20.00%)");
        // VaR is a loss: rendered negative, stressed value with the base below it.
        expect(screen.getByText("-$36,500.00")).toBeInTheDocument();
        expect(screen.getByText("before: -$31,000.00")).toBeInTheDocument();
        expect(screen.getByText("-$45,200.00")).toBeInTheDocument();
        expect(screen.getByTestId("scenario-histogram").children).toHaveLength(4);
        expect(screen.getByText(/2,000 Monte Carlo/)).toBeInTheDocument();
        expect(screen.queryByRole("status")).not.toBeInTheDocument();
    });

    it("shows the backend error", async () => {
        mockInvoke.mockRejectedValue("price_shock_pct must be in (-100, 1000]");
        render(<ScenarioBuilder />);

        fireEvent.click(screen.getByText("Apply Shock"));

        expect(await screen.findByRole("alert")).toHaveTextContent("price_shock_pct must be in (-100, 1000]");
        expect(screen.getByText("Apply Shock").closest("button")).not.toBeDisabled();
    });

    it("does not run with an invalid spot price", () => {
        render(<ScenarioBuilder />);

        fireEvent.change(screen.getByLabelText("Spot ($)"), { target: { value: "0" } });

        expect(screen.getByText("Apply Shock").closest("button")).toBeDisabled();
        expect(screen.getByText("Simulate Crash").closest("button")).toBeDisabled();
        fireEvent.click(screen.getByText("Apply Shock"));
        expect(mockInvoke).not.toHaveBeenCalled();
    });
});
