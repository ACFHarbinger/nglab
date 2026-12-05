/**
 * @module components/ThemeToggle
 * @description Header button switching between the dark and light themes.
 */
import { Moon, Sun } from "lucide-react";
import { useTheme } from "../hooks/useTheme";

/** Icon button that toggles the dark / light theme. */
export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();
  const next = theme === "dark" ? "light" : "dark";

  return (
    <button
      type="button"
      onClick={toggleTheme}
      title={`Switch to ${next} theme`}
      aria-label={`Switch to ${next} theme`}
      className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
    >
      {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
    </button>
  );
}
