package binance

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Symbol is a Binance spot market.
type Symbol struct {
	// Raw is the lower-case Binance stream symbol, e.g. "btcusdt".
	Raw string
	// Canonical is the nglab BASE-QUOTE form, e.g. "BTC-USDT".
	Canonical string
}

// quoteAssets are the quote currencies ParseSymbol recognizes, longest first
// so that e.g. "FDUSD" wins over "USD" suffixes and "USDT" over "USD".
var quoteAssets = []string{
	"FDUSD",
	"USDT", "USDC", "TUSD", "BUSD",
	"BTC", "ETH", "BNB", "DAI", "EUR", "GBP", "TRY", "BRL", "JPY", "AUD",
}

// maxCanonicalLen is the proto limit on Tick.symbol (tick.proto).
const maxCanonicalLen = 24

// ParseSymbol validates a Binance spot symbol such as "btcusdt" or "BTCUSDT"
// and splits it into BASE-QUOTE using a table of known quote assets. Symbols
// whose quote asset is not in the table are rejected rather than guessed.
func ParseSymbol(s string) (Symbol, error) {
	raw := strings.ToLower(strings.TrimSpace(s))
	if raw == "" {
		return Symbol{}, errors.New("binance: empty symbol")
	}
	for _, r := range raw {
		if (r < 'a' || r > 'z') && (r < '0' || r > '9') {
			return Symbol{}, fmt.Errorf("binance: symbol %q: only letters and digits are allowed", s)
		}
	}
	upper := strings.ToUpper(raw)
	for _, q := range quoteAssets {
		base, ok := strings.CutSuffix(upper, q)
		if !ok || base == "" {
			continue
		}
		canonical := base + "-" + q
		if len(canonical) > maxCanonicalLen {
			return Symbol{}, fmt.Errorf("binance: symbol %q: canonical form %q exceeds %d bytes", s, canonical, maxCanonicalLen)
		}
		return Symbol{Raw: raw, Canonical: canonical}, nil
	}
	return Symbol{}, fmt.Errorf("binance: symbol %q: unknown quote asset (known: %s)", s, strings.Join(quoteAssets, ", "))
}

// StreamKind is a Binance public market-data stream type.
type StreamKind string

// Supported stream kinds.
const (
	// BookTicker streams best bid/ask price and quantity updates in real time
	// (<symbol>@bookTicker). Spot bookTicker messages carry no event time.
	BookTicker StreamKind = "bookTicker"
	// Trade streams individual trades (<symbol>@trade).
	Trade StreamKind = "trade"
)

// ParseStreamKind accepts "bookTicker" or "trade" (case-insensitive).
func ParseStreamKind(s string) (StreamKind, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "bookticker":
		return BookTicker, nil
	case "trade":
		return Trade, nil
	}
	return "", fmt.Errorf("binance: unknown stream %q (want bookTicker or trade)", s)
}

// bookTickerMsg is a spot <symbol>@bookTicker payload:
//
//	{"u":400900217,"s":"BNBUSDT","b":"25.35","B":"31.21","a":"25.36","A":"40.66"}
//
// encoding/json prefers exact key matches, so "b"/"B" and "a"/"A" map to the
// right fields.
type bookTickerMsg struct {
	UpdateID uint64 `json:"u"`
	Symbol   string `json:"s"`
	Bid      string `json:"b"`
	BidQty   string `json:"B"`
	Ask      string `json:"a"`
	AskQty   string `json:"A"`
}

// tradeMsg is a <symbol>@trade payload:
//
//	{"e":"trade","E":1672515782136,"s":"BNBBTC","t":12345,"p":"0.001","q":"100","T":1672515782136,"m":true,"M":true}
type tradeMsg struct {
	Event     string `json:"e"`
	EventTime int64  `json:"E"`
	Symbol    string `json:"s"`
	TradeID   uint64 `json:"t"`
	Price     string `json:"p"`
	Qty       string `json:"q"`
	TradeTime int64  `json:"T"`
}

// book is a decoded top-of-book update.
type book struct {
	bid, bidSize, ask, askSize float64
}

// trade is a decoded trade; eventTimeMs is the venue event time in ms.
type trade struct {
	price, size float64
	eventTimeMs int64
}

func parsePrice(field, v string) (float64, error) {
	if v == "" {
		return 0, fmt.Errorf("missing %s", field)
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", field, err)
	}
	if f < 0 || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("%s: invalid value %q", field, v)
	}
	return f, nil
}

// decodeBookTicker decodes a bookTicker payload for wantSymbol (upper-case
// Binance form, e.g. "BTCUSDT").
func decodeBookTicker(data []byte, wantSymbol string) (book, error) {
	var m bookTickerMsg
	if err := json.Unmarshal(data, &m); err != nil {
		return book{}, fmt.Errorf("bookTicker: %w", err)
	}
	if m.Symbol != wantSymbol {
		return book{}, fmt.Errorf("bookTicker: symbol %q, want %q", m.Symbol, wantSymbol)
	}
	var b book
	var err error
	if b.bid, err = parsePrice("b", m.Bid); err != nil {
		return book{}, fmt.Errorf("bookTicker: %w", err)
	}
	if b.bidSize, err = parsePrice("B", m.BidQty); err != nil {
		return book{}, fmt.Errorf("bookTicker: %w", err)
	}
	if b.ask, err = parsePrice("a", m.Ask); err != nil {
		return book{}, fmt.Errorf("bookTicker: %w", err)
	}
	if b.askSize, err = parsePrice("A", m.AskQty); err != nil {
		return book{}, fmt.Errorf("bookTicker: %w", err)
	}
	return b, nil
}

// decodeTrade decodes a trade payload for wantSymbol.
func decodeTrade(data []byte, wantSymbol string) (trade, error) {
	var m tradeMsg
	if err := json.Unmarshal(data, &m); err != nil {
		return trade{}, fmt.Errorf("trade: %w", err)
	}
	if m.Event != "trade" {
		return trade{}, fmt.Errorf("trade: event %q, want \"trade\"", m.Event)
	}
	if m.Symbol != wantSymbol {
		return trade{}, fmt.Errorf("trade: symbol %q, want %q", m.Symbol, wantSymbol)
	}
	var t trade
	var err error
	if t.price, err = parsePrice("p", m.Price); err != nil {
		return trade{}, fmt.Errorf("trade: %w", err)
	}
	if t.size, err = parsePrice("q", m.Qty); err != nil {
		return trade{}, fmt.Errorf("trade: %w", err)
	}
	if m.EventTime <= 0 {
		return trade{}, errors.New("trade: missing event time E")
	}
	t.eventTimeMs = m.EventTime
	return t, nil
}
