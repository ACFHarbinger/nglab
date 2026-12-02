/**
 * @module components/models/ModelSelect
 * @description Dropdown listing the trained models returned by the
 * `list_trained_models` Tauri command.
 */
import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { RefreshCw } from "lucide-react";
import { ModelMetadata } from "./ModelCard";

/** Props for {@link ModelSelect}. */
interface ModelSelectProps {
  /** Selected model name; "" means "use the globally active model". */
  value: string;
  /** Called with the selected model name ("" for the active model). */
  onChange: (modelName: string) => void;
  /** Id of the underlying `<select>`, for an external label. */
  id?: string;
}

/**
 * Model picker for inference. Fetches the trained model list on mount and on
 * demand (refresh button); the first option defers to the active model set in
 * the Model Registry.
 */
export function ModelSelect({ value, onChange, id = "trained-model-select" }: ModelSelectProps) {
  const [models, setModels] = useState<ModelMetadata[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);

  const refresh = useCallback(() => setReloadToken((t) => t + 1), []);

  useEffect(() => {
    let cancelled = false;
    setIsLoading(true);
    setError(null);
    invoke<ModelMetadata[]>("list_trained_models")
      .then((list) => {
        if (cancelled) return;
        setModels(Array.isArray(list) ? list.filter((m) => m && typeof m.name === "string") : []);
      })
      .catch((e) => {
        if (cancelled) return;
        setModels([]);
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadToken]);

  return (
    <div className="space-y-2">
      <label htmlFor={id} className="text-xs text-slate-500">
        Trained Model
      </label>
      <div className="flex gap-2">
        <select
          id={id}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          disabled={isLoading}
          className="flex-1 min-w-0 bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
        >
          <option value="">Active model (Model Registry)</option>
          {models.map((m) => (
            <option key={m.name} value={m.name}>
              {m.architecture ? `${m.name} (${m.architecture})` : m.name}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={refresh}
          disabled={isLoading}
          title="Refresh model list"
          aria-label="Refresh model list"
          className="p-2 rounded-lg border border-slate-800 text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw size={14} className={isLoading ? "animate-spin" : ""} />
        </button>
      </div>
      {error && <p className="text-xs text-rose-400">Failed to load models: {error}</p>}
      {!isLoading && !error && models.length === 0 && (
        <p className="text-xs text-slate-500">No trained models found.</p>
      )}
    </div>
  );
}
