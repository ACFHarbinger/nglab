# `components/models/`: Model registry

Browse, compare, document and activate the trained ML models available to the
inference backend. `ModelRegistryTab` (default export) is the root, mounted by
`App.tsx` as the **Models** tab.

## Components

| Component | Role |
| :--- | :--- |
| `ModelRegistryTab` | Filterable grid of models with architecture filters, multi-select for comparison, and the active-model marker. |
| `ModelCard` | One model: metadata (`ModelMetadata`), a compare checkbox and Deploy, Inspect (opens the documentation panel) and Export to ONNX buttons. |
| `ModelComparisonView` | Side-by-side table of architecture, size and metrics for the selected models. |
| `ModelDocumentationPanel` | Slide-out panel with generated documentation (architecture, training config, input/output spec). |

## Data sources

| Tauri command | Used by | Purpose |
| :--- | :--- | :--- |
| `list_trained_models` | Registry, comparison and documentation fallbacks | List model metadata. |
| `get_active_model` / `set_active_model` | `ModelRegistryTab` | Read and change the model used for inference ("Deploy"). |
| `get_model_details` | `ModelComparisonView` | Metrics for one model (`{ modelName }`). |
| `get_model_documentation` | `ModelDocumentationPanel` | Documentation for one model (`{ modelName }`). |

Models are produced by the offline Python pipeline or the Training tab
(`train_model`); this folder only reads and selects them.

## Notes

- `ModelCard` renders an Export (ONNX) button, but `ModelRegistryTab` does not
  pass an `onExport` handler yet, so it does nothing.
