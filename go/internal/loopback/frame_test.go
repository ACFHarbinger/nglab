package loopback

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// prefix returns a 4-byte big-endian length prefix.
func prefix(n uint32) []byte {
	return binary.BigEndian.AppendUint32(nil, n)
}

// strictReader serves data and fails the test if anything reads past it: a
// reader that rejects an oversized prefix must not touch the body.
type strictReader struct {
	t    *testing.T
	data []byte
}

func (r *strictReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		r.t.Errorf("read past the length prefix (len(p)=%d): the body must not be read", len(p))
		return 0, io.EOF
	}
	n := copy(p, r.data)
	r.data = r.data[n:]
	return n, nil
}

func TestWriteReadFrameRoundTrip(t *testing.T) {
	cases := []struct {
		name    string
		payload []byte
	}{
		{"empty", []byte{}},
		{"small", []byte("tick")},
		{"1 KiB", bytes.Repeat([]byte{0xAB}, 1024)},
		{"exactly MaxFrameLen", bytes.Repeat([]byte{0x5A}, MaxFrameLen)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := WriteFrame(&buf, tc.payload); err != nil {
				t.Fatalf("WriteFrame: %v", err)
			}
			if got, want := buf.Len(), FrameLenPrefix+len(tc.payload); got != want {
				t.Fatalf("wrote %d bytes, want %d", got, want)
			}
			if got := binary.BigEndian.Uint32(buf.Bytes()[:4]); int(got) != len(tc.payload) {
				t.Fatalf("big-endian prefix = %d, want %d", got, len(tc.payload))
			}
			got, err := ReadFrame(&buf)
			if err != nil {
				t.Fatalf("ReadFrame: %v", err)
			}
			if !bytes.Equal(got, tc.payload) {
				t.Fatalf("round-trip mismatch (%d bytes back, %d sent)", len(got), len(tc.payload))
			}
			if _, err := ReadFrame(&buf); err != io.EOF {
				t.Fatalf("after the last frame: got %v, want io.EOF", err)
			}
		})
	}
}

func TestWriteFrameRejectsOversize(t *testing.T) {
	var buf bytes.Buffer
	err := WriteFrame(&buf, make([]byte, MaxFrameLen+1))
	if !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("got %v, want ErrFrameTooLarge", err)
	}
	if buf.Len() != 0 {
		t.Fatalf("an oversized frame must not be partially written: %d bytes written", buf.Len())
	}
}

func TestReadRejectsOversizeBeforeBody(t *testing.T) {
	for _, n := range []uint32{MaxFrameLen + 1, 16 << 20, math.MaxUint32} {
		if _, err := ReadFrame(&strictReader{t: t, data: prefix(n)}); !errors.Is(err, ErrFrameTooLarge) {
			t.Errorf("ReadFrame with prefix %d: got %v, want ErrFrameTooLarge", n, err)
		}
		if _, err := ReadMessage(&strictReader{t: t, data: prefix(n)}); !errors.Is(err, ErrFrameTooLarge) {
			t.Errorf("ReadMessage with prefix %d: got %v, want ErrFrameTooLarge", n, err)
		}
	}
}

func TestReadFrameTruncated(t *testing.T) {
	cases := []struct {
		name string
		wire []byte
		want error
	}{
		{"empty stream is a clean EOF", nil, io.EOF},
		{"1 prefix byte", []byte{0}, io.ErrUnexpectedEOF},
		{"3 prefix bytes", []byte{0, 0, 0}, io.ErrUnexpectedEOF},
		{"prefix without body", prefix(10), io.ErrUnexpectedEOF},
		{"half a body", append(prefix(10), 1, 2, 3, 4, 5), io.ErrUnexpectedEOF},
		{"one byte short", append(prefix(3), 1, 2), io.ErrUnexpectedEOF},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ReadFrame(bytes.NewReader(tc.wire)); err != tc.want {
				t.Fatalf("ReadFrame: got %v, want %v", err, tc.want)
			}
			if _, err := ReadMessage(bytes.NewReader(tc.wire)); err != tc.want {
				t.Fatalf("ReadMessage: got %v, want %v", err, tc.want)
			}
		})
	}
}

func sampleFrames() map[string]*pb.Frame {
	hist := make([]uint64, 32)
	for i := range hist {
		hist[i] = uint64(i * i)
	}
	return map[string]*pb.Frame{
		"heartbeat": {Payload: &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{
			Daemon: "crypto-daemon", Version: "0.1.0", Seq: 1, TsNanos: 1_764_000_000_000_000_000,
		}}},
		"tick": {Payload: &pb.Frame_Tick{Tick: &pb.Tick{
			Symbol: "BTC-USDT", Venue: "binance", Bid: 97_000.5, Ask: 97_001.25,
			BidSize: 1.5, AskSize: 0.75, Last: 97_001, LastSize: 0.01,
			ExchangeTsNanos: 1_764_000_000_000_000_001, RecvTsNanos: 1_764_000_000_000_500_000, Seq: 42,
		}}},
		"balance update": {Payload: &pb.Frame_BalanceUpdate{BalanceUpdate: &pb.BalanceUpdate{
			Venue: "binance", Asset: "USDT", Free: 1000.25, Locked: 50, TsNanos: 7,
		}}},
		"order": {Payload: &pb.Frame_Order{Order: &pb.Order{
			Id: 9, ClientId: "c-1", Symbol: "ETH-USDT", Venue: "hft-sim",
			Side: pb.Side_SIDE_SELL, OrderType: pb.OrderType_ORDER_TYPE_STOP_LIMIT,
			TimeInForce: pb.TimeInForce_TIME_IN_FORCE_IOC, Price: 3000, StopPrice: 3010,
			Qty: 2, FilledQty: 0.5, Status: pb.OrderStatus_ORDER_STATUS_PARTIALLY_FILLED, TsNanos: 8,
		}}},
		"position": {Payload: &pb.Frame_Position{Position: &pb.Position{
			Symbol: "ETH-USDT", Venue: "hft-sim", Qty: -0.5, AvgPrice: 3000,
			UnrealizedPnl: -1.5, RealizedPnl: 4.25, TsNanos: 9,
		}}},
		"hft telemetry": {Payload: &pb.Frame_HftTelemetry{HftTelemetry: &pb.HftTelemetry{
			Seq: 10, TicksProcessed: 1_000_000, OrdersMatched: 500_000, P50LatencyNs: 80,
			P99LatencyNs: 400, MaxLatencyNs: 12_000, LastWriteTsc: 123_456_789,
			LastWriteUnixNanos: 1_764_000_000_000_000_000, BestBid: 100, BestAsk: 100.05,
			LatencyHist: hist,
		}}},
		"no payload": {},
	}
}

func TestEncodeDecodeFrameRoundTrip(t *testing.T) {
	for name, f := range sampleFrames() {
		t.Run(name, func(t *testing.T) {
			wire, err := EncodeFrame(f)
			if err != nil {
				t.Fatalf("EncodeFrame: %v", err)
			}
			body, err := proto.Marshal(f)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(wire, append(prefix(uint32(len(body))), body...)) {
				t.Fatalf("wire bytes are not prefix(len) + proto.Marshal(frame)")
			}
			if cap(wire) != len(wire) {
				t.Fatalf("EncodeFrame allocated %d bytes for a %d-byte frame; want one exact allocation",
					cap(wire), len(wire))
			}

			// Trailing bytes belong to the next frame and must not be consumed.
			got, n, err := DecodeFrame(append(bytes.Clone(wire), 0xEE, 0xEE))
			if err != nil {
				t.Fatalf("DecodeFrame: %v", err)
			}
			if n != len(wire) {
				t.Fatalf("DecodeFrame consumed %d bytes, want %d", n, len(wire))
			}
			if !proto.Equal(got, f) {
				t.Fatalf("DecodeFrame mismatch:\n got  %v\n want %v", got, f)
			}

			var stream bytes.Buffer
			if err := WriteMessage(&stream, f); err != nil {
				t.Fatalf("WriteMessage: %v", err)
			}
			if !bytes.Equal(stream.Bytes(), wire) {
				t.Fatal("WriteMessage and EncodeFrame disagree")
			}
			back, err := ReadMessage(&stream)
			if err != nil {
				t.Fatalf("ReadMessage: %v", err)
			}
			if !proto.Equal(back, f) {
				t.Fatalf("ReadMessage mismatch:\n got  %v\n want %v", back, f)
			}
		})
	}
}

// EncodeFrame marshals with cached sizes. A frame that is changed between two
// encodes (the normal reuse pattern, not a concurrent change) must not be
// encoded with the sizes cached by the first call.
func TestEncodeFrameAfterModification(t *testing.T) {
	tk := &pb.Tick{Symbol: "BTC", Venue: "binance", Seq: 1}
	f := &pb.Frame{Payload: &pb.Frame_Tick{Tick: tk}}
	edits := []func(){
		func() { tk.Symbol = strings.Repeat("ETH-USDT", 40) }, // nested message grows past 127 bytes
		func() { tk.Venue = "" },                              // and shrinks
		func() { tk.Seq = 1 << 62 },
		func() { f.Payload = &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{Daemon: "d", Seq: 3}} },
	}
	for i, edit := range edits {
		if _, err := EncodeFrame(f); err != nil {
			t.Fatalf("edit %d: EncodeFrame before: %v", i, err)
		}
		edit()
		wire, err := EncodeFrame(f)
		if err != nil {
			t.Fatalf("edit %d: EncodeFrame after: %v", i, err)
		}
		got, n, err := DecodeFrame(wire)
		if err != nil || n != len(wire) || !proto.Equal(got, f) {
			t.Fatalf("edit %d: decoded %v (n=%d of %d, err %v), want %v", i, got, n, len(wire), err, f)
		}
	}
}

func TestReadMessageStream(t *testing.T) {
	frames := sampleFrames()
	order := []string{"heartbeat", "tick", "balance update", "order", "position", "hft telemetry"}
	var stream bytes.Buffer
	for _, name := range order {
		if err := WriteMessage(&stream, frames[name]); err != nil {
			t.Fatalf("WriteMessage(%s): %v", name, err)
		}
	}
	for _, name := range order {
		got, err := ReadMessage(&stream)
		if err != nil {
			t.Fatalf("ReadMessage(%s): %v", name, err)
		}
		if !proto.Equal(got, frames[name]) {
			t.Fatalf("frame %s mismatch:\n got  %v\n want %v", name, got, frames[name])
		}
	}
	if _, err := ReadMessage(&stream); err != io.EOF {
		t.Fatalf("after the last frame: got %v, want io.EOF", err)
	}
}

// tickWithSymbolLen builds a Frame whose serialized size is exactly
// symbolLen+10 bytes for 2 MiB <= symbolLen < 256 MiB: 1 tag + 4 varint bytes
// for the Tick field and the same again for its symbol field.
func tickWithSymbolLen(symbolLen int) *pb.Frame {
	return &pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{Symbol: strings.Repeat("A", symbolLen)}}}
}

func TestEncodeFrameSizeLimit(t *testing.T) {
	cases := []struct {
		name    string
		size    int
		wantErr error
	}{
		{"exactly MaxFrameLen", MaxFrameLen, nil},
		{"one byte over", MaxFrameLen + 1, ErrFrameTooLarge},
		{"far over", 2 * MaxFrameLen, ErrFrameTooLarge},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := tickWithSymbolLen(tc.size - 10)
			if got := proto.Size(f); got != tc.size {
				t.Fatalf("test setup: proto.Size = %d, want %d", got, tc.size)
			}
			wire, err := EncodeFrame(f)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("EncodeFrame: got %v, want %v", err, tc.wantErr)
			}
			if tc.wantErr != nil {
				var buf bytes.Buffer
				if err := WriteMessage(&buf, f); !errors.Is(err, tc.wantErr) || buf.Len() != 0 {
					t.Fatalf("WriteMessage: got %v with %d bytes written, want %v and nothing written",
						err, buf.Len(), tc.wantErr)
				}
				return
			}
			got, n, err := DecodeFrame(wire)
			if err != nil || n != FrameLenPrefix+MaxFrameLen {
				t.Fatalf("DecodeFrame of a max-size frame: n=%d err=%v", n, err)
			}
			if len(got.GetTick().GetSymbol()) != tc.size-10 {
				t.Fatal("max-size frame did not round-trip")
			}
		})
	}
}

func TestEncodeFrameInvalid(t *testing.T) {
	cases := []struct {
		name string
		f    *pb.Frame
	}{
		{"nil frame", nil},
		{"invalid UTF-8 in a proto3 string", &pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{Symbol: "BTC-\xff"}}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := EncodeFrame(tc.f); !errors.Is(err, ErrInvalidFrame) {
				t.Fatalf("got %v, want ErrInvalidFrame", err)
			}
		})
	}
}

func TestDecodeFrameErrors(t *testing.T) {
	cases := []struct {
		name string
		buf  []byte
		want error
	}{
		{"empty buffer", nil, io.ErrUnexpectedEOF},
		{"partial prefix", []byte{0, 0, 1}, io.ErrUnexpectedEOF},
		{"prefix only", prefix(10), io.ErrUnexpectedEOF},
		{"partial body", append(prefix(10), 1, 2), io.ErrUnexpectedEOF},
		{"oversize prefix alone", prefix(MaxFrameLen + 1), ErrFrameTooLarge},
		{"max uint32 prefix", prefix(math.MaxUint32), ErrFrameTooLarge},
		// 0x0A = field 1 (tick), wire type 2, then a length (127) past the end.
		{"malformed body", append(prefix(2), 0x0A, 0x7F), ErrInvalidFrame},
		// Field 0 is never valid in protobuf.
		{"field number zero", append(prefix(2), 0x00, 0x00), ErrInvalidFrame},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, n, err := DecodeFrame(tc.buf)
			if !errors.Is(err, tc.want) || f != nil || n != 0 {
				t.Fatalf("got (%v, %d, %v), want (nil, 0, %v)", f, n, err, tc.want)
			}
			if tc.want == ErrInvalidFrame {
				if _, err := ReadMessage(bytes.NewReader(tc.buf)); !errors.Is(err, ErrInvalidFrame) {
					t.Fatalf("ReadMessage: got %v, want ErrInvalidFrame", err)
				}
			}
		})
	}
}

func TestDecodeFrameUnknownPayloadIsEmpty(t *testing.T) {
	// A newer producer may add a payload kind (additive evolution): field 15,
	// wire type 2, zero length. It must decode with no payload set so the
	// reader can drop and count it instead of failing.
	f, n, err := DecodeFrame(append(prefix(2), 15<<3|2, 0))
	if err != nil {
		t.Fatalf("DecodeFrame: %v", err)
	}
	if n != 6 || f.GetPayload() != nil {
		t.Fatalf("got n=%d payload=%T, want n=6 and no payload", n, f.GetPayload())
	}
}
