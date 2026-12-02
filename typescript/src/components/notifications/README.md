# `components/notifications/`: Alerts and notifications

Price-alert creation and the notification inbox of the trading terminal. Both
components are opened from the terminal header in `terminal/TerminalLayout`
(alert icon and bell icon).

## Components

| Component | Role |
| :--- | :--- |
| `AlertConfig` | Modal form to create an alert for the selected market (`symbol`, `currentPrice` props; `onClose`, `onAlertCreated` callbacks). |
| `NotificationCenter` | Slide-in panel listing active alerts and received notifications, with "clear all". Polls every 5 s while open. |

## Data sources

| Tauri command | Used for |
| :--- | :--- |
| `add_alert` | Create an alert: `{ alertType, target, value }`, where `alertType` is `PriceAbove` or `PriceBelow`. |
| `get_alerts` | Active alerts for the inbox. |
| `get_notifications` | Notifications raised by the backend. |
| `clear_notifications` | Clear the notification list. |

Alerts and notifications are kept in memory by the Tauri backend
(`typescript/src-tauri/src/commands/notifications.rs`).
