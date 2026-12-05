# `components/strategy/`: Visual strategy builder

A no-code editor for rule-based trading strategies: "when these conditions
hold, take these actions". `StrategyBuilder` is rendered by
`terminal/TerminalLayout` as the terminal's **Strategy** tab.

## Components

| Component | Role |
| :--- | :--- |
| `StrategyBuilder` | Strategy name plus editable lists of conditions and actions. |
| `ConditionBlock` | Edits one `Condition`: Price, Indicator (for example RSI or SMA with a period) or Time check, with an operator (`>`, `<`, `=`, crosses above/below) and a value. |
| `ActionBlock` | Edits one `StrategyAction`: Buy, Sell or Close, with quantity and Market/Limit order type. |

Each block is controlled (`onChange` with the updated object, `onRemove`), and
IDs are generated with `nanoid`.

## Data sources

None: the strategy lives only in component state. The "View Code" and "Save
Strategy" buttons have no handlers yet, so strategies are neither persisted
nor executed.

Executing a strategy belongs to the backend (Rust simulation, or Python for
learned policies); this editor would serialize `Condition[]` and
`StrategyAction[]` and hand them to a Tauri command.

## Notes

- Not to be confused with `options/StrategyBuilder`, an options payoff tool.
