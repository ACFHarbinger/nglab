package pb_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// maxFrameLen is the loopback frame cap from docs/adr/0013-polyglot-ipc-contracts.md.
const maxFrameLen = 4 << 20

var errFrameTooLarge = errors.New("frame length exceeds 4 MiB")

// writeFrame and readFrame implement the ADR-0013 wire format
// (4-byte big-endian u32 length + serialized nglab.v1.Frame) so the test
// exercises the exact bytes the Rust reader consumes.
func writeFrame(w io.Writer, f *pb.Frame) error {
	body, err := proto.Marshal(f)
	if err != nil {
		return err
	}
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], uint32(len(body)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	_, err = w.Write(body)
	return err
}

func readFrame(r io.Reader) (*pb.Frame, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(hdr[:])
	if n > maxFrameLen {
		return nil, errFrameTooLarge
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(r, body); err != nil {
		return nil, err
	}
	f := &pb.Frame{}
	if err := proto.Unmarshal(body, f); err != nil {
		return nil, err
	}
	return f, nil
}

func sampleFrames() []*pb.Frame {
	hist := make([]uint64, 32)
	for i := range hist {
		hist[i] = uint64(i * i)
	}
	return []*pb.Frame{
		{Payload: &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{
			Daemon: "crypto-daemon", Version: "0.1.0", Seq: 1, TsNanos: 1_764_000_000_000_000_000,
		}}},
		{Payload: &pb.Frame_Tick{Tick: &pb.Tick{
			Symbol: "BTC-USDT", Venue: "binance", Bid: 97_000.5, Ask: 97_001.25,
			BidSize: 1.5, AskSize: 0.75, Last: 97_001, LastSize: 0.01,
			ExchangeTsNanos: 1_764_000_000_000_000_001, RecvTsNanos: 1_764_000_000_000_500_000, Seq: 42,
		}}},
		{Payload: &pb.Frame_BalanceUpdate{BalanceUpdate: &pb.BalanceUpdate{
			Venue: "binance", Asset: "USDT", Free: 1000.25, Locked: 50, TsNanos: 7,
		}}},
		{Payload: &pb.Frame_Order{Order: &pb.Order{
			Id: 9, ClientId: "c-1", Symbol: "ETH-USDT", Venue: "hft-sim",
			Side: pb.Side_SIDE_SELL, OrderType: pb.OrderType_ORDER_TYPE_STOP_LIMIT,
			TimeInForce: pb.TimeInForce_TIME_IN_FORCE_IOC, Price: 3000, StopPrice: 3010,
			Qty: 2, FilledQty: 0.5, Status: pb.OrderStatus_ORDER_STATUS_PARTIALLY_FILLED, TsNanos: 8,
		}}},
		{Payload: &pb.Frame_Position{Position: &pb.Position{
			Symbol: "ETH-USDT", Venue: "hft-sim", Qty: -0.5, AvgPrice: 3000,
			UnrealizedPnl: -1.5, RealizedPnl: 4.25, TsNanos: 9,
		}}},
		{Payload: &pb.Frame_HftTelemetry{HftTelemetry: &pb.HftTelemetry{
			Seq: 10, TicksProcessed: 1_000_000, OrdersMatched: 500_000, P50LatencyNs: 80,
			P99LatencyNs: 400, MaxLatencyNs: 12_000, LastWriteTsc: 123_456_789,
			LastWriteUnixNanos: 1_764_000_000_000_000_000, BestBid: 100, BestAsk: 100.05,
			LatencyHist: hist,
		}}},
	}
}

func TestFrameRoundTripLengthPrefixed(t *testing.T) {
	frames := sampleFrames()
	var buf bytes.Buffer
	for _, f := range frames {
		if err := writeFrame(&buf, f); err != nil {
			t.Fatalf("writeFrame: %v", err)
		}
	}
	for i, want := range frames {
		got, err := readFrame(&buf)
		if err != nil {
			t.Fatalf("readFrame #%d: %v", i, err)
		}
		if !proto.Equal(got, want) {
			t.Fatalf("frame #%d mismatch:\n got  %v\n want %v", i, got, want)
		}
	}
	if _, err := readFrame(&buf); err != io.EOF {
		t.Fatalf("expected io.EOF after the last frame, got %v", err)
	}
}

func TestFrameLengthPrefixIsBigEndian(t *testing.T) {
	var buf bytes.Buffer
	f := &pb.Frame{Payload: &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{Daemon: "d", Seq: 1}}}
	if err := writeFrame(&buf, f); err != nil {
		t.Fatal(err)
	}
	body, err := proto.Marshal(f)
	if err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	if got := binary.BigEndian.Uint32(raw[:4]); int(got) != len(body) || len(raw) != 4+len(body) {
		t.Fatalf("prefix %d / total %d, want %d / %d", got, len(raw), len(body), 4+len(body))
	}
	if !bytes.Equal(raw[4:], body) {
		t.Fatal("payload bytes differ from proto.Marshal output")
	}
}

func TestFrameRejectsOversizedLength(t *testing.T) {
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], maxFrameLen+1)
	if _, err := readFrame(bytes.NewReader(hdr[:])); !errors.Is(err, errFrameTooLarge) {
		t.Fatalf("a length prefix above 4 MiB must be rejected before reading the body, got %v", err)
	}
}

func TestFrameUnknownPayloadIsIgnorable(t *testing.T) {
	// A newer producer may send a payload case this reader does not know
	// (additive evolution). Field 15, wire type 2 (length-delimited), 0 bytes.
	f := &pb.Frame{}
	if err := proto.Unmarshal([]byte{15<<3 | 2, 0}, f); err != nil {
		t.Fatalf("unknown oneof member must decode, got %v", err)
	}
	if f.GetPayload() != nil {
		t.Fatalf("unknown member must leave payload unset, got %T", f.GetPayload())
	}
}

func TestEnumNumbersAreStable(t *testing.T) {
	// Wire values are part of the contract (and mirrored by cpp/include/nglab_pod.hpp).
	cases := []struct {
		name string
		got  int32
		want int32
	}{
		{"SIDE_BUY", int32(pb.Side_SIDE_BUY), 1},
		{"SIDE_SELL", int32(pb.Side_SIDE_SELL), 2},
		{"ORDER_TYPE_LIMIT", int32(pb.OrderType_ORDER_TYPE_LIMIT), 1},
		{"ORDER_TYPE_MARKET", int32(pb.OrderType_ORDER_TYPE_MARKET), 2},
		{"ORDER_TYPE_STOP", int32(pb.OrderType_ORDER_TYPE_STOP), 3},
		{"ORDER_TYPE_STOP_LIMIT", int32(pb.OrderType_ORDER_TYPE_STOP_LIMIT), 4},
		{"TIME_IN_FORCE_POST_ONLY", int32(pb.TimeInForce_TIME_IN_FORCE_POST_ONLY), 5},
		{"ORDER_STATUS_EXPIRED", int32(pb.OrderStatus_ORDER_STATUS_EXPIRED), 8},
	}
	for _, c := range cases {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
}
