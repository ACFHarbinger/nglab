# `components/training/`: Training pipeline monitor

A job-queue style view of model training runs: status, progress, epochs and
loss/reward curves. `TrainingDashboard` is rendered by
`terminal/TerminalLayout` as the terminal's **Training Pipeline** tab.

## Components

| Component | Role |
| :--- | :--- |
| `TrainingDashboard` | Job list (`TrainingJob`: model, status, progress, epoch, loss, reward, timing) with a selectable job detail pane and Recharts loss/reward curves (one demo series shared by all jobs). |

## Data sources

None: the jobs (`mockJobs`) and the metric curves (`mockMetrics`) are
generated in the component, and no Tauri command or event is used.

The working training flow is `src/components/TrainingTab.tsx` (the
**Training** tab in `App.tsx`). It calls `list_csv_columns` and `train_model`
and listens to the `training-progress` event. A real job monitor here would
subscribe to the same event. Heavy RL training stays in the offline Python
pipeline (see `AGENTS.md`).
