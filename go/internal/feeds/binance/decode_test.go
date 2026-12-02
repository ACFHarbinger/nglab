package binance

import (
	"strings"
	"testing"
)

func TestParseSymbol(t *testing.T) {
	cases := []struct {
		in, raw, canonical string
		wantErr            string
	}{
		{in: "btcusdt", raw: "btcusdt", canonical: "BTC-USDT"},
		{in: " ETHUSDT ", raw: "ethusdt", canonical: "ETH-USDT"},
		{in: "ethbtc", raw: "ethbtc", canonical: "ETH-BTC"},
		{in: "btcfdusd", raw: "btcfdusd", canonical: "BTC-FDUSD"},
		{in: "solusdc", raw: "solusdc", canonical: "SOL-USDC"},
		{in: "1000satsusdt", raw: "1000satsusdt", canonical: "1000SATS-USDT"},
		{in: "", wantErr: "empty"},
		{in: "usdt", wantErr: "unknown quote"},
		{in: "btc-usdt", wantErr: "letters and digits"},
		{in: "btcxyz", wantErr: "unknown quote"},
		{in: strings.Repeat("a", 30) + "usdt", wantErr: "exceeds"},
	}
	for _, tc := range cases {
		t.Run(tc.in, func(t *testing.T) {
			got, err := ParseSymbol(tc.in)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("ParseSymbol(%q) err = %v, want containing %q", tc.in, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got.Raw != tc.raw || got.Canonical != tc.canonical {
				t.Fatalf("ParseSymbol(%q) = %+v, want {%s %s}", tc.in, got, tc.raw, tc.canonical)
			}
		})
	}
}

func TestParseStreamKind(t *testing.T) {
	cases := []struct {
		in      string
		want    StreamKind
		wantErr bool
	}{
		{in: "bookTicker", want: BookTicker},
		{in: "BOOKTICKER", want: BookTicker},
		{in: "trade", want: Trade},
		{in: "aggTrade", wantErr: true},
		{in: "", wantErr: true},
	}
	for _, tc := range cases {
		got, err := ParseStreamKind(tc.in)
		if (err != nil) != tc.wantErr || got != tc.want {
			t.Errorf("ParseStreamKind(%q) = %q, %v; want %q, err %v", tc.in, got, err, tc.want, tc.wantErr)
		}
	}
}

func TestDecodeBookTicker(t *testing.T) {
	cases := []struct {
		name    string
		msg     string
		want    book
		wantErr string
	}{
		{
			name: "binance doc example",
			msg:  `{"u":400900217,"s":"BTCUSDT","b":"25.35190000","B":"31.21000000","a":"25.36520000","A":"40.66000000"}`,
			want: book{bid: 25.3519, bidSize: 31.21, ask: 25.3652, askSize: 40.66},
		},
		{name: "wrong symbol", msg: `{"u":1,"s":"ETHUSDT","b":"1","B":"1","a":"1","A":"1"}`, wantErr: "symbol"},
		{name: "missing ask", msg: `{"u":1,"s":"BTCUSDT","b":"1","B":"1","A":"1"}`, wantErr: "missing a"},
		{name: "bad number", msg: `{"u":1,"s":"BTCUSDT","b":"x","B":"1","a":"1","A":"1"}`, wantErr: "b:"},
		{name: "NaN", msg: `{"u":1,"s":"BTCUSDT","b":"NaN","B":"1","a":"1","A":"1"}`, wantErr: "invalid"},
		{name: "negative", msg: `{"u":1,"s":"BTCUSDT","b":"1","B":"-1","a":"1","A":"1"}`, wantErr: "invalid"},
		{name: "not json", msg: `nope`, wantErr: "bookTicker"},
		{name: "numbers instead of strings", msg: `{"u":1,"s":"BTCUSDT","b":1,"B":"1","a":"1","A":"1"}`, wantErr: "bookTicker"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := decodeBookTicker([]byte(tc.msg), "BTCUSDT")
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want containing %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestDecodeTrade(t *testing.T) {
	cases := []struct {
		name    string
		msg     string
		want    trade
		wantErr string
	}{
		{
			name: "binance doc example",
			msg:  `{"e":"trade","E":1672515782136,"s":"BTCUSDT","t":12345,"p":"0.001","q":"100","T":1672515782136,"m":true,"M":true}`,
			want: trade{price: 0.001, size: 100, eventTimeMs: 1672515782136},
		},
		{name: "wrong event", msg: `{"e":"aggTrade","E":1,"s":"BTCUSDT","p":"1","q":"1"}`, wantErr: "event"},
		{name: "wrong symbol", msg: `{"e":"trade","E":1,"s":"ETHBTC","p":"1","q":"1"}`, wantErr: "symbol"},
		{name: "missing event time", msg: `{"e":"trade","s":"BTCUSDT","p":"1","q":"1"}`, wantErr: "event time"},
		{name: "missing qty", msg: `{"e":"trade","E":1,"s":"BTCUSDT","p":"1"}`, wantErr: "missing q"},
		{name: "subscription ack", msg: `{"result":null,"id":1}`, wantErr: "event"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := decodeTrade([]byte(tc.msg), "BTCUSDT")
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want containing %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}
