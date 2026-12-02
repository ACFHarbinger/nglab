package metrics

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Path is where the server exposes the metrics.
const Path = "/metrics"

// shutdownTimeout bounds how long Serve waits for in-flight scrapes.
const shutdownTimeout = time.Second

// Server serves a Metrics registry over HTTP on 127.0.0.1:<port> only. It is
// separate from the loopback bridge port: the bridge speaks length-prefixed
// Protobuf to a single reader, this speaks the Prometheus text format.
type Server struct {
	port int
	srv  *http.Server
	ln   net.Listener
}

// NewServer returns a Server for m on 127.0.0.1:port. Port 0 picks a free
// port (tests); the daemon treats --metrics-port=0 as disabled and never
// creates a Server.
func NewServer(port int, m *Metrics) *Server {
	mux := http.NewServeMux()
	mux.Handle(Path, promhttp.HandlerFor(m.Registry(), promhttp.HandlerOpts{
		Registry:            m.Registry(), // promhttp_* self-metrics
		ErrorHandling:       promhttp.ContinueOnError,
		MaxRequestsInFlight: 4,
	}))
	return &Server{
		port: port,
		srv: &http.Server{
			Handler:           mux,
			ReadHeaderTimeout: 5 * time.Second,
			ReadTimeout:       10 * time.Second,
			WriteTimeout:      10 * time.Second,
			IdleTimeout:       60 * time.Second,
		},
	}
}

// Listen binds 127.0.0.1:<port>. It is separate from Serve so the caller can
// tell a bind failure apart from a later serve error.
func (s *Server) Listen() error {
	ln, err := net.Listen("tcp4", net.JoinHostPort("127.0.0.1", strconv.Itoa(s.port)))
	if err != nil {
		return fmt.Errorf("metrics: listen: %w", err)
	}
	s.ln = ln
	return nil
}

// Addr returns the bound address, or "" before Listen.
func (s *Server) Addr() string {
	if s.ln == nil {
		return ""
	}
	return s.ln.Addr().String()
}

// Serve serves until ctx is done, then shuts down gracefully (bounded by one
// second) and returns nil. Listen must have succeeded first.
func (s *Server) Serve(ctx context.Context) error {
	if s.ln == nil {
		return errors.New("metrics: Serve called before Listen")
	}
	errc := make(chan error, 1)
	go func() { errc <- s.srv.Serve(s.ln) }()
	select {
	case err := <-errc:
		return fmt.Errorf("metrics: serve: %w", err)
	case <-ctx.Done():
	}
	sctx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := s.srv.Shutdown(sctx); err != nil {
		_ = s.srv.Close()
	}
	if err := <-errc; err != nil && !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("metrics: serve: %w", err)
	}
	return nil
}
