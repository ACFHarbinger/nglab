/**
 * @module hooks/useTheme
 * @description Dark / light theme state, persisted in localStorage and applied
 * as `data-theme` on the document root (see the theme variables in index.css).
 */
import { useCallback, useLayoutEffect, useState } from "react";

/** Available UI themes. */
export type Theme = "dark" | "light";

/** localStorage key holding the selected theme. */
export const THEME_STORAGE_KEY = "nglab-theme";

/** Theme used when nothing valid is stored (the UI is designed dark-first). */
export const DEFAULT_THEME: Theme = "dark";

function isTheme(value: unknown): value is Theme {
  return value === "dark" || value === "light";
}

/** Reads the persisted theme, falling back to {@link DEFAULT_THEME}. */
export function readStoredTheme(): Theme {
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    return isTheme(stored) ? stored : DEFAULT_THEME;
  } catch {
    return DEFAULT_THEME;
  }
}

/** Applies a theme to the document root (`data-theme` and `color-scheme`). */
export function applyTheme(theme: Theme): void {
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
}

/**
 * Returns the current theme and setters. The theme is applied to the document
 * before paint and persisted on every change.
 */
export function useTheme() {
  const [theme, setTheme] = useState<Theme>(readStoredTheme);

  useLayoutEffect(() => {
    applyTheme(theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Storage can be unavailable (private mode); the theme still applies.
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  }, []);

  return { theme, setTheme, toggleTheme };
}
