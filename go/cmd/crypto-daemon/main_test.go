package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ACFHarbinger/nglab/go/internal/loopback"
)

const ioTimeout = 10 * time.Second

// childEnv makes the test binary act as the daemon: TestMain runs main() with
// the arguments in childArgsEnv instead of the tests.
const (
	childEnv     = "NGLAB_CRYPTO_DAEMON_TEST_CHILD"
	childArgsEnv = "NGLAB_CRYPTO_DAEMON_TEST_ARGS"
)

func TestMain(m *testing.M) {
	if os.Getenv(childEnv) == "1" {
		os.Args = append([]string{daemonName}, strings.Fields(os.Getenv(childArgsEnv))...)
		main()
		return // main exits; not reached
	}
	os.Exit(m.Run())
}

// freePort returns a 127.0.0.1 port that was free a moment ago, the way the
// Rust hub picks one.
func freePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

// dialRetry dials addr until the daemon is listening.
func dialRetry(t *testing.T, addr string) net.Conn {
	t.Helper()
	deadline := time.Now().Add(ioTimeout)
	for {
		conn, err := net.DialTimeout("tcp", addr, time.Second)
		if err == nil {
			t.Cleanup(func() { _ = conn.Close() })
			return conn
		}
		if time.Now().After(deadline) {
			t.Fatalf("daemon never listened on %s: %v", addr, err)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func expectFirstHeartbeat(t *testing.T, conn net.Conn) {
	t.Helper()
	if err := conn.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
		t.Fatal(err)
	}
	f, err := loopback.ReadMessage(conn)
	if err != nil {
		t.Fatalf("ReadMessage: %v", err)
	}
	hb := f.GetHeartbeat()
	if hb == nil || hb.GetSeq() != 1 || hb.GetDaemon() != daemonName || hb.GetVersion() != version {
		t.Fatalf("first frame = %v, want Heartbeat{daemon %q, version %q, seq 1}", f, daemonName, version)
	}
}

func TestRunUsageErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want int
	}{
		{"missing port", nil, exitUsage},
		{"port zero", []string{"--port=0"}, exitUsage},
		{"negative port", []string{"--port=-1"}, exitUsage},
		{"port too large", []string{"--port=65536"}, exitUsage},
		{"port not a number", []string{"--port=abc"}, exitUsage},
		{"unknown flag", []string{"--port=54321", "--bogus"}, exitUsage},
		{"positional argument", []string{"--port=54321", "extra"}, exitUsage},
		{"queue zero", []string{"--port=54321", "--queue=0"}, exitUsage},
		{"bad log level", []string{"--port=54321", "--log-level=loud"}, exitUsage},
		{"help", []string{"-h"}, exitOK},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			if got := run(context.Background(), tc.args, &stdout, &stderr); got != tc.want {
				t.Fatalf("exit %d, want %d; stderr:\n%s", got, tc.want, stderr.String())
			}
			if stdout.Len() != 0 {
				t.Fatalf("nothing may be written to stdout, got %q", stdout.String())
			}
		})
	}
}

func TestRunVersion(t *testing.T) {
	var stdout bytes.Buffer
	if got := run(context.Background(), []string{"--version"}, &stdout, io.Discard); got != exitOK {
		t.Fatalf("exit %d, want 0", got)
	}
	if strings.TrimSpace(stdout.String()) != version {
		t.Fatalf("--version printed %q, want %q", stdout.String(), version)
	}
}

func TestRunBindFailureExitsOne(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port
	var stderr bytes.Buffer
	if got := run(context.Background(), []string{"--port=" + strconv.Itoa(port)}, io.Discard, &stderr); got != exitFailure {
		t.Fatalf("exit %d, want 1 for a port in use; stderr:\n%s", got, stderr.String())
	}
}

func TestRunServesUntilCancelled(t *testing.T) {
	port := freePort(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var stdout bytes.Buffer
	codec := make(chan int, 1)
	go func() { codec <- run(ctx, []string{"--port=" + strconv.Itoa(port)}, &stdout, io.Discard) }()

	conn := dialRetry(t, net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	expectFirstHeartbeat(t, conn)

	cancel()
	select {
	case code := <-codec:
		if code != exitOK {
			t.Fatalf("exit %d after cancel, want 0", code)
		}
	case <-time.After(ioTimeout):
		t.Fatal("run did not return after cancel")
	}
	if stdout.Len() != 0 {
		t.Fatalf("nothing may be written to stdout, got %q", stdout.String())
	}
}

// TestSignalsExitZero runs the real main() in a child process and checks the
// lifecycle contract: heartbeat first, then SIGTERM/SIGINT -> exit 0 within 2 s.
func TestSignalsExitZero(t *testing.T) {
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGINT} {
		t.Run(sig.String(), func(t *testing.T) {
			port := freePort(t)
			var stdout, stderr bytes.Buffer
			cmd := exec.Command(os.Args[0], "-test.run=^$")
			cmd.Env = append(os.Environ(), childEnv+"=1", childArgsEnv+"=--port="+strconv.Itoa(port))
			cmd.Stdout, cmd.Stderr = &stdout, &stderr
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			// stdout/stderr may be read only after done is closed (exec copies
			// them in its own goroutines until Wait returns).
			done := make(chan struct{})
			var waitErr error
			go func() {
				waitErr = cmd.Wait()
				close(done)
			}()
			t.Cleanup(func() {
				_ = cmd.Process.Kill()
				<-done
			})

			conn := dialRetry(t, net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
			expectFirstHeartbeat(t, conn)

			if err := cmd.Process.Signal(sig); err != nil {
				t.Fatal(err)
			}
			began := time.Now()
			select {
			case <-done:
			case <-time.After(ioTimeout):
				_ = cmd.Process.Kill()
				<-done
				t.Fatalf("daemon still running %v after %v; stderr:\n%s", ioTimeout, sig, stderr.String())
			}
			if err := waitErr; err != nil {
				var ee *exec.ExitError
				if errors.As(err, &ee) {
					t.Fatalf("exit status %d after %v, want 0; stderr:\n%s", ee.ExitCode(), sig, stderr.String())
				}
				t.Fatal(err)
			}
			if took := time.Since(began); took > 2*time.Second {
				t.Errorf("exit took %v after %v; ADR-0013 allows 2 s", took, sig)
			}
			if stdout.Len() != 0 {
				t.Errorf("nothing may be written to stdout, got %q", stdout.String())
			}
			if !strings.Contains(stderr.String(), "shut down cleanly") {
				t.Errorf("stderr lacks the clean-shutdown log:\n%s", stderr.String())
			}

			// The reader connection was closed by the daemon.
			if err := conn.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
				t.Fatal(err)
			}
			for {
				if _, err := loopback.ReadMessage(conn); err != nil {
					var ne net.Error
					if errors.As(err, &ne) && ne.Timeout() {
						t.Fatal("reader connection still open after the daemon exited")
					}
					break
				}
			}
		})
	}
}
