# `components/explanations/`: Model explainability

Visualizations that explain model predictions: feature importance,
attention maps, SHAP values and prediction confidence.

## Components

| Component | Role | Mounted by |
| :--- | :--- | :--- |
| `ExplanationView` (default export) | Feature-importance bar chart (Recharts) and an optional attention heatmap. Takes `ExplanationData` and `isLoading`. | `PredictionTab.tsx` (**Intelligence** tab) |
| `SHAPSummaryPlot` | SHAP summary plot of per-feature contributions. Exports `MOCK_SHAP_DATA`. | Not mounted |
| `PredictionConfidence` | Prediction interval and out-of-distribution indicators. Exports `MOCK_PREDICTION`. | Not mounted |

## Data sources

None of these components call the backend; they render the data passed in.
`PredictionTab` fills `ExplanationView` after a `predict_trained_model` run,
but the importances and attention matrix it passes are random placeholders,
not model outputs. The other two components ship demo data constants.

Real explanations would come from the offline Python pipeline (SHAP,
attention weights) exported alongside the model and served by a Rust
command.
