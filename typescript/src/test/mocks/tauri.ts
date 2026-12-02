import { vi } from "vitest";

// Tauri's `invoke` always returns a Promise, so the default mock resolves
// (to `undefined`) instead of returning `undefined` synchronously; otherwise
// any component that chains `.then()` on an un-stubbed command throws.
// Tests override this per command with `mockResolvedValue(Once)` /
// `mockImplementation`.
export const mockInvoke = vi.fn((): Promise<unknown> => Promise.resolve(undefined));
export const mockListen = vi.fn(() => Promise.resolve(() => { }));
export const mockEmit = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
    invoke: mockInvoke,
}));

vi.mock("@tauri-apps/api/event", () => ({
    listen: mockListen,
    emit: mockEmit,
}));
