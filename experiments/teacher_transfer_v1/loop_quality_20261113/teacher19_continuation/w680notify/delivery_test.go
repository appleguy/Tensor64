package w680notify

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRetryAndPersistDedup(t *testing.T) {
	p := filepath.Join(t.TempDir(), "state.json")
	d, e := Open(p)
	if e != nil {
		t.Fatal(e)
	}
	n := 0
	sender := func(_ context.Context, body string) error {
		n++
		if n <= 3 && !strings.Contains(body, "sqqwen") {
			t.Fatal(body)
		}
		if n < 3 {
			return errors.New("retry")
		}
		return nil
	}
	if e = d.Deliver(context.Background(), "abc12345", "sqqwen", "END SUCCESS", sender, time.Second); e != nil {
		t.Fatal(e)
	}
	d, e = Open(p)
	if e != nil {
		t.Fatal(e)
	}
	if e = d.Deliver(context.Background(), "abc12345", "sqqwen", "END SUCCESS", sender, time.Second); e != nil || n != 3 {
		t.Fatalf("%v %d", e, n)
	}
	if e = d.Deliver(context.Background(), "abc12345", "sqnemo", "ERROR", sender, time.Second); e != nil || n != 4 {
		t.Fatalf("%v %d", e, n)
	}
}
func TestFailureDoesNotPremark(t *testing.T) {
	p := filepath.Join(t.TempDir(), "state.json")
	d, e := Open(p)
	if e != nil {
		t.Fatal(e)
	}
	n := 0
	bad := func(context.Context, string) error { n++; return errors.New("failed") }
	if d.Deliver(context.Background(), "abc12345", "sqqwen", "ERROR", bad, time.Second) == nil || n != 3 {
		t.Fatal(n)
	}
	if _, e = os.Stat(p); !errors.Is(e, os.ErrNotExist) {
		t.Fatal(e)
	}
	good := func(context.Context, string) error { n++; return nil }
	if e = d.Deliver(context.Background(), "abc12345", "sqqwen", "ERROR", good, time.Second); e != nil || n != 4 {
		t.Fatalf("%v %d", e, n)
	}
}
func TestCancellationAndInvalidInput(t *testing.T) {
	d, e := Open(filepath.Join(t.TempDir(), "state.json"))
	if e != nil {
		t.Fatal(e)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	n := 0
	s := func(ctx context.Context, body string) error { n++; <-ctx.Done(); return ctx.Err() }
	if !errors.Is(d.Deliver(ctx, "abc12345", "sqnemo", "ERROR", s, time.Millisecond), context.Canceled) || n != 0 {
		t.Fatal(n)
	}
	if d.Deliver(context.Background(), "../bad", "sqnemo", "ERROR", s, time.Millisecond) == nil {
		t.Fatal("invalid accepted")
	}
	if d.Deliver(context.Background(), "abc12345", "sqnemo", "ERROR", s, time.Millisecond) == nil || n != 3 {
		t.Fatal(n)
	}
}
func TestPersistenceFailureAllowsRetry(t *testing.T) {
	dir := t.TempDir()
	d, e := Open(filepath.Join(dir, "missing", "state.json"))
	if e != nil {
		t.Fatal(e)
	}
	n := 0
	s := func(context.Context, string) error { n++; return nil }
	if d.Deliver(context.Background(), "abc12345", "sqqwen", "ERROR", s, time.Second) == nil {
		t.Fatal("persist succeeded")
	}
	if e = os.Mkdir(filepath.Join(dir, "missing"), 0700); e != nil {
		t.Fatal(e)
	}
	if e = d.Deliver(context.Background(), "abc12345", "sqqwen", "ERROR", s, time.Second); e != nil || n != 2 {
		t.Fatalf("%v %d", e, n)
	}
}
