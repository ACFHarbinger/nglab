package loopback

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"google.golang.org/protobuf/proto"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// FrameLenPrefix is the size of the big-endian uint32 length prefix in front
// of every frame body.
const FrameLenPrefix = 4

// MaxFrameLen is the largest frame body allowed on the bridge: 4 MiB
// (4,194,304 bytes). The limit counts only the body, not the prefix.
const MaxFrameLen = 4 << 20

var (
	// ErrFrameTooLarge reports a frame body larger than MaxFrameLen. Writers
	// return it before writing any byte. Readers return it right after the
	// length prefix, before allocating or reading the body; the stream cannot
	// be re-synchronized after it, so the connection must be dropped.
	ErrFrameTooLarge = errors.New("loopback: frame body exceeds the 4 MiB limit")

	// ErrInvalidFrame reports a frame body that is not a valid serialized
	// nglab.v1.Frame, or a frame that cannot be encoded (nil, or a proto3
	// string field holding invalid UTF-8). On the read side it is fatal for
	// the connection, like ErrFrameTooLarge.
	ErrInvalidFrame = errors.New("loopback: invalid nglab.v1.Frame")
)

// WriteFrame writes one frame: a 4-byte big-endian length followed by payload,
// in a single Write call. A payload longer than MaxFrameLen is rejected with
// ErrFrameTooLarge and nothing is written.
func WriteFrame(w io.Writer, payload []byte) error {
	if len(payload) > MaxFrameLen {
		return fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, len(payload))
	}
	buf := make([]byte, FrameLenPrefix+len(payload))
	// len(payload) <= MaxFrameLen, so the conversion is lossless.
	binary.BigEndian.PutUint32(buf, uint32(len(payload)))
	copy(buf[FrameLenPrefix:], payload)
	_, err := w.Write(buf)
	return err
}

// ReadFrame reads one frame written by WriteFrame and returns its body.
//
// It returns io.EOF only when r ends cleanly on a frame boundary, and
// io.ErrUnexpectedEOF when r ends inside the prefix or the body. A length
// prefix above MaxFrameLen yields ErrFrameTooLarge before any body byte is
// read or allocated.
func ReadFrame(r io.Reader) ([]byte, error) {
	var hdr [FrameLenPrefix]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n, err := bodyLen(hdr[:])
	if err != nil {
		return nil, err
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(r, body); err != nil {
		if err == io.EOF {
			// The prefix promised a body: ending here is a truncated frame.
			err = io.ErrUnexpectedEOF
		}
		return nil, err
	}
	return body, nil
}

// EncodeFrame serializes f into one wire frame (length prefix + body), the Go
// counterpart of the Rust nglab::pb::encode_frame. It returns ErrFrameTooLarge
// when the body would exceed MaxFrameLen, and ErrInvalidFrame for a nil frame
// or a frame protobuf refuses to marshal. A frame with no payload set encodes
// fine; readers drop it (ADR-0013 §2).
//
// The result is allocated once, at its exact size: the body is sized first
// and then marshaled with the sizes that pass cached. Like every protobuf
// marshal, f must not be modified while EncodeFrame runs.
func EncodeFrame(f *pb.Frame) ([]byte, error) {
	if f == nil {
		return nil, fmt.Errorf("%w: nil frame", ErrInvalidFrame)
	}
	size := proto.Size(f) // also refreshes the size caches used below
	if size > MaxFrameLen {
		return nil, fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, size)
	}
	buf := make([]byte, FrameLenPrefix, FrameLenPrefix+size)
	buf, err := proto.MarshalOptions{UseCachedSize: true}.MarshalAppend(buf, f)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidFrame, err)
	}
	// The two checks below can only fail if f was modified concurrently
	// after proto.Size; the bytes may then be inconsistent, so drop them.
	n := len(buf) - FrameLenPrefix
	if n > MaxFrameLen {
		return nil, fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, n)
	}
	if n != size {
		return nil, fmt.Errorf("%w: body is %d bytes but was sized as %d (frame modified while encoding)",
			ErrInvalidFrame, n, size)
	}
	binary.BigEndian.PutUint32(buf[:FrameLenPrefix], uint32(n))
	return buf, nil
}

// DecodeFrame decodes the wire frame at the start of buf, the Go counterpart
// of the Rust nglab::pb::decode_frame. It returns the frame and the number of
// bytes (prefix + body) it consumed.
//
// If buf does not yet hold a complete frame, DecodeFrame returns
// io.ErrUnexpectedEOF: read more bytes and retry. A prefix above MaxFrameLen
// yields ErrFrameTooLarge as soon as the 4 prefix bytes are present, and a
// malformed body yields ErrInvalidFrame; both are fatal for the connection.
// A frame whose payload is unset (empty, or a payload kind this build does not
// know) decodes without error; the caller decides whether to drop it.
func DecodeFrame(buf []byte) (*pb.Frame, int, error) {
	if len(buf) < FrameLenPrefix {
		return nil, 0, io.ErrUnexpectedEOF
	}
	n, err := bodyLen(buf[:FrameLenPrefix])
	if err != nil {
		return nil, 0, err
	}
	end := FrameLenPrefix + n
	if len(buf) < end {
		return nil, 0, io.ErrUnexpectedEOF
	}
	f, err := unmarshalFrame(buf[FrameLenPrefix:end])
	if err != nil {
		return nil, 0, err
	}
	return f, end, nil
}

// WriteMessage encodes f with EncodeFrame and writes it to w in a single Write
// call. Nothing is written if encoding fails.
func WriteMessage(w io.Writer, f *pb.Frame) error {
	wire, err := EncodeFrame(f)
	if err != nil {
		return err
	}
	_, err = w.Write(wire)
	return err
}

// ReadMessage reads one frame from r with ReadFrame and decodes its body. It
// returns the ReadFrame errors unchanged and ErrInvalidFrame for a body that
// is not a valid nglab.v1.Frame.
func ReadMessage(r io.Reader) (*pb.Frame, error) {
	body, err := ReadFrame(r)
	if err != nil {
		return nil, err
	}
	return unmarshalFrame(body)
}

// bodyLen parses a 4-byte length prefix and enforces MaxFrameLen.
func bodyLen(prefix []byte) (int, error) {
	n := binary.BigEndian.Uint32(prefix)
	if n > MaxFrameLen {
		return 0, fmt.Errorf("%w: length prefix %d", ErrFrameTooLarge, n)
	}
	return int(n), nil
}

func unmarshalFrame(body []byte) (*pb.Frame, error) {
	f := &pb.Frame{}
	if err := proto.Unmarshal(body, f); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidFrame, err)
	}
	return f, nil
}
