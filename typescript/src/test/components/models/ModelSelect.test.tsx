import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { ModelSelect } from "../../../components/models/ModelSelect";
import { invoke } from "@tauri-apps/api/core";

const mockInvoke = invoke as unknown as ReturnType<typeof vi.fn>;

const models = [
    { name: "ppo_v1", filename: "ppo_v1.pt", size_bytes: 1, modified_ts: 1, architecture: "PPO" },
    { name: "lstm_v2", filename: "lstm_v2.pt", size_bytes: 1, modified_ts: 2, architecture: "LSTM" },
];

describe("ModelSelect", () => {
    beforeEach(() => {
        vi.clearAllMocks();
    });

    it("lists the trained models returned by the backend", async () => {
        mockInvoke.mockResolvedValue(models);
        render(<ModelSelect value="" onChange={vi.fn()} />);

        expect(await screen.findByRole("option", { name: "ppo_v1 (PPO)" })).toBeInTheDocument();
        expect(screen.getByRole("option", { name: "lstm_v2 (LSTM)" })).toBeInTheDocument();
        expect(screen.getByRole("option", { name: "Active model (Model Registry)" })).toBeInTheDocument();
        expect(mockInvoke).toHaveBeenCalledWith("list_trained_models");
    });

    it("reports the selected model name", async () => {
        mockInvoke.mockResolvedValue(models);
        const onChange = vi.fn();
        render(<ModelSelect value="" onChange={onChange} />);
        await screen.findByRole("option", { name: "lstm_v2 (LSTM)" });

        fireEvent.change(screen.getByLabelText("Trained Model"), { target: { value: "lstm_v2" } });
        expect(onChange).toHaveBeenCalledWith("lstm_v2");
    });

    it("shows an empty state when the backend returns no list", async () => {
        mockInvoke.mockResolvedValue(undefined);
        render(<ModelSelect value="" onChange={vi.fn()} />);
        expect(await screen.findByText("No trained models found.")).toBeInTheDocument();
    });

    it("shows the error and recovers on refresh", async () => {
        mockInvoke.mockRejectedValueOnce("model_weights missing").mockResolvedValueOnce(models);
        render(<ModelSelect value="" onChange={vi.fn()} />);

        expect(await screen.findByText("Failed to load models: model_weights missing")).toBeInTheDocument();

        fireEvent.click(screen.getByLabelText("Refresh model list"));
        expect(await screen.findByRole("option", { name: "ppo_v1 (PPO)" })).toBeInTheDocument();
        await waitFor(() => expect(mockInvoke).toHaveBeenCalledTimes(2));
    });
});
