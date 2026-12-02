// Package loopback implements the local IPC bridge from the Go Crypto Daemon to
// the Rust hub, as specified in docs/adr/0013-polyglot-ipc-contracts.md §2.
//
// Transport: a TCP server on 127.0.0.1:<port>, never any other address. The
// daemon is the server and the only writer; the Rust hub is the client and the
// only reader. The stream is one-way: bytes received from the reader are
// discarded.
//
// Framing: every frame is a 4-byte big-endian uint32 length L followed by
// exactly L bytes of a serialized nglab.v1.Frame (package pb). L is at most
// [MaxFrameLen] (4 MiB). [WriteFrame] and [ReadFrame] move raw frame bodies;
// [EncodeFrame], [DecodeFrame], [WriteMessage] and [ReadMessage] convert
// between the wire format and *pb.Frame values. They mirror the Rust reference
// codec nglab::pb::{encode_frame, decode_frame}.
//
// Liveness: [Server] sends a Heartbeat frame (seq 1) as the first frame of
// every connection and then one per heartbeat interval (1 s by default), with
// seq increasing by 1, whether or not data frames are flowing.
package loopback
