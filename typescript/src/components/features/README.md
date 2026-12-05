# `components/features/`: Feature engineering

Browse the model input features, design derived features and check their
statistical properties. `FeaturesTab` (default export) is the root, mounted by
`App.tsx` as the **Features** tab.

## Components

| Component | Role |
| :--- | :--- |
| `FeaturesTab` | Switches between the Catalog and Validation views and opens the builder modal. |
| `FeatureCatalog` | Feature definitions grouped by category (momentum, volatility, trend, microstructure, volume) with formulas and summary statistics. |
| `FeatureBuilder` | Modal for composing a derived feature from transformation steps (lag, lead, rolling, diff, math); `onSave` receives `{ name, steps }`. |
| `FeatureValidation` | Distribution histogram and stationarity (ADF) results for one feature. Exports `MOCK_VALIDATION_RESULT`. |

## Data sources

No backend calls. The catalog statistics and the validation result are demo
data defined in the components, and `FeaturesTab` only logs the feature saved
from the builder.

The production feature pipeline lives in the Rust core and the offline
Python training code; connecting this UI means exposing those definitions and
validation results through Tauri commands.
