# `components/data-manager/`: Historical data management

Browse, inspect and delete the historical CSV datasets on disk (for example
Polymarket price dumps written by the scraper). `DataManagerTab` (default
export) is the root, mounted by `App.tsx` as the **Data** tab.

## Components

| Component | Role |
| :--- | :--- |
| `DataManagerTab` | Page layout: storage overview, data-quality summary and the catalog. |
| `DataCatalog` | Searchable table of datasets with column preview and delete (after confirmation). Exports `DatasetInfo`. |

## Data sources

| Tauri command | Used for |
| :--- | :--- |
| `list_datasets` | Lists files under `data/polymarket` (relative to the backend's working directory; created if missing). |
| `list_csv_columns` | Column names for the preview of one CSV (`{ csvPath }`). |
| `delete_dataset` | Deletes a dataset file (`{ path }`). |

## Notes

- The storage usage, integrity and gap-detection figures in
  `DataManagerTab` are static, and its "Analyze Quality" and "Batch Export"
  buttons have no handlers yet.
- Not to be confused with `../data/DataCatalog`, an unmounted prototype.
