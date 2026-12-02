import { render, screen, fireEvent, renderHook, act } from "@testing-library/react";
import { describe, it, expect, beforeEach } from "vitest";
import { useTheme, THEME_STORAGE_KEY, readStoredTheme } from "../../hooks/useTheme";
import { ThemeToggle } from "../../components/ThemeToggle";

describe("useTheme", () => {
    beforeEach(() => {
        window.localStorage.clear();
        delete document.documentElement.dataset.theme;
        document.documentElement.style.colorScheme = "";
    });

    it("defaults to dark and applies it to the document", () => {
        const { result } = renderHook(() => useTheme());
        expect(result.current.theme).toBe("dark");
        expect(document.documentElement.dataset.theme).toBe("dark");
        expect(document.documentElement.style.colorScheme).toBe("dark");
    });

    it("restores the persisted theme and ignores invalid values", () => {
        window.localStorage.setItem(THEME_STORAGE_KEY, "light");
        expect(readStoredTheme()).toBe("light");

        window.localStorage.setItem(THEME_STORAGE_KEY, "sepia");
        expect(readStoredTheme()).toBe("dark");
    });

    it("toggles, applies and persists the theme", () => {
        const { result } = renderHook(() => useTheme());
        act(() => result.current.toggleTheme());

        expect(result.current.theme).toBe("light");
        expect(document.documentElement.dataset.theme).toBe("light");
        expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");

        act(() => result.current.toggleTheme());
        expect(document.documentElement.dataset.theme).toBe("dark");
        expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    });
});

describe("ThemeToggle", () => {
    beforeEach(() => {
        window.localStorage.clear();
        delete document.documentElement.dataset.theme;
    });

    it("switches between dark and light on click", () => {
        render(<ThemeToggle />);

        fireEvent.click(screen.getByRole("button", { name: "Switch to light theme" }));
        expect(document.documentElement.dataset.theme).toBe("light");

        fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
        expect(document.documentElement.dataset.theme).toBe("dark");
    });
});
