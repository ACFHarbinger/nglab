# `components/settings/`: Exchange integration settings

Manage exchange API credentials and reconnect exchange connectors.
`SettingsView` is rendered by `terminal/TerminalLayout` as the terminal's
**Settings** tab.

## Components

| Component | Role |
| :--- | :--- |
| `SettingsView` | Form to save an exchange API key and secret, the list of saved integrations with delete buttons, and a "reconnect" action. |

## Data sources

| Tauri command | Used for |
| :--- | :--- |
| `list_integrations` | Saved integrations (loaded on mount and after changes). |
| `save_exchange_integration` | Store credentials: `{ exchange, apiKey, secret }`. |
| `delete_integration` | Remove an integration: `{ id }`. |
| `reconnect_exchanges` | Rebuild the exchange connectors from the stored credentials. |

Credentials are encrypted in the backend Vault
(`typescript/src-tauri/src/commands/integrations.rs`), so the Vault must be
unlocked (see `VaultTab.tsx`); the backend answers "Vault is locked"
otherwise.

## Notes

- `list_integrations` currently returns each integration's full decrypted
  `config` (API key and secret) to the UI, although this view only needs the
  service name and creation date. Do not log or render those fields.
- Polymarket credentials are managed separately in `AccountTab.tsx`
  (`save_polymarket_integration`).
