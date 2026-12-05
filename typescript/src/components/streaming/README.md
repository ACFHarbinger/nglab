# `components/streaming/`: Streaming status

Visual health indicator for the real-time market data stream.
`StreamStatusIndicator` is mounted once by `App.tsx` in the application
chrome.

## Components

| Component | Role |
| :--- | :--- |
| `StreamStatusIndicator` | Shows the connection status (connecting, connected, retrying, idle) with its message, latency in ms and messages per second, or a disabled state when global streaming is off. |

## Data sources

Reads `stats` and `isGlobalStreamingEnabled` from `useStreaming()`
(`src/context/StreamingContext.tsx`), so it must render inside
`StreamingProvider`. It calls no commands itself: the stats are written by
`hooks/usePolymarket`, which forwards the `health` and `status` payloads of
the `polymarket-streaming-event` Tauri event into the context.

The global streaming toggle and login gating also live in
`StreamingContext`; data hooks check them through `hooks/useStreamingGuard`.
