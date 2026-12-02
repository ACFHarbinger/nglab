import { render, screen, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { TerminalChart } from "../../../components/terminal/TerminalChart";
import { createChart } from "lightweight-charts";

describe("TerminalChart", () => {
    const mockSetData = vi.fn();
    const mockFitContent = vi.fn();
    const mockApplyOptions = vi.fn();
    const mockRemove = vi.fn();

    const mockSeries = {
        setData: mockSetData,
    };

    const mockTimeScale = {
        fitContent: mockFitContent,
    };

    const mockChart = {
        addSeries: vi.fn(() => mockSeries),
        removeSeries: vi.fn(),
        timeScale: vi.fn(() => mockTimeScale),
        priceScale: vi.fn(() => ({ applyOptions: vi.fn() })),
        applyOptions: mockApplyOptions,
        remove: mockRemove,
    };

    beforeEach(() => {
        vi.clearAllMocks();
        (createChart as any).mockReturnValue(mockChart);
    });

    it("should initialize chart on mount", async () => {
        render(<TerminalChart data={[]} />);

        expect(createChart).toHaveBeenCalled();
        expect(mockChart.addSeries).toHaveBeenCalled();
    });

    it("should update data when props change", async () => {
        const { rerender } = render(<TerminalChart data={[]} />);

        const data = [{ time: 1000, value: 10 }];
        rerender(<TerminalChart data={data} />);

        await waitFor(() => {
            expect(mockSetData).toHaveBeenCalledWith(data);
            expect(mockFitContent).toHaveBeenCalled();
        });
    });

    it("keeps the same hooks when data goes from empty to loaded", () => {
        const { rerender } = render(<TerminalChart data={[]} />);
        expect(screen.getByText("Loading chart data...")).toBeInTheDocument();

        // Before the fix this threw "Rendered more hooks than during the previous render".
        expect(() =>
            rerender(<TerminalChart data={[{ time: 1, value: 1 }, { time: 2, value: 2 }]} />),
        ).not.toThrow();
        expect(screen.queryByText("Loading chart data...")).not.toBeInTheDocument();
    });

    it("fits the view once per data set, not on every live tick", () => {
        const base = [{ time: 1, value: 1 }, { time: 2, value: 2 }];
        const { rerender } = render(<TerminalChart data={base} />);
        expect(mockFitContent).toHaveBeenCalledTimes(1);

        rerender(<TerminalChart data={[...base, { time: 3, value: 3 }]} />);
        expect(mockFitContent).toHaveBeenCalledTimes(1);

        rerender(<TerminalChart data={[{ time: 100, value: 5 }]} />);
        expect(mockFitContent).toHaveBeenCalledTimes(2);
    });

    it("maps data to OHLC candles for the HeikinAshi chart type", () => {
        render(
            <TerminalChart
                chartType="HeikinAshi"
                data={[{ time: 5, open: 1, high: 3, low: 0.5, close: 2 }]}
            />,
        );

        expect(mockSetData).toHaveBeenLastCalledWith([
            { time: 5, open: 1, high: 3, low: 0.5, close: 2 },
        ]);
    });

    it("should handle resize", async () => {
        render(<TerminalChart data={[]} />);

        // Simulate resize
        window.dispatchEvent(new Event("resize"));

        await waitFor(() => {
            expect(mockApplyOptions).toHaveBeenCalled();
        });
    });

    it("should cleanup on unmount", async () => {
        const { unmount } = render(<TerminalChart data={[]} />);
        unmount();
        expect(mockRemove).toHaveBeenCalled();
    });
});
