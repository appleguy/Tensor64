package main

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestEvents(t *testing.T) {
	for _, x := range []struct {
		a       arm
		elapsed time.Duration
		expired bool
		want    string
	}{
		{arm{Status: "PREPARED"}, 0, false, ""}, {arm{Status: "PREPARED"}, 5 * time.Minute, false, "ERROR missing attempt"},
		{arm{Status: "RUNNING", Live: false}, 0, false, "ERROR dead process"}, {arm{Status: "RUNNING", Live: true}, 0, false, ""},
		{arm{Status: "SUCCESS"}, 0, false, "END SUCCESS"}, {arm{Status: "ERROR rc=1"}, 0, false, "ERROR exit"},
		{arm{Status: "RUNNING", Live: true}, 0, true, "ERROR deadline"},
	} {
		if got := event(x.a, x.elapsed, x.expired); got != x.want {
			t.Fatalf("%+v: %q", x, got)
		}
	}
}
func TestDedupAndIdentity(t *testing.T) {
	s := state{ID: "abc12345", Sent: map[string]bool{}}
	a := arm{Name: "sqqwen", Run: runs[0]}
	n := 0
	send := func(arm, string) error { n++; return nil }
	notify(&s, a, "ERROR exit", send)
	notify(&s, a, "ERROR exit", send)
	if n != 1 || !terminal(s, a) {
		t.Fatal(n)
	}
	s.ID = "def12345"
	if terminal(s, a) {
		t.Fatal("continuation identity ignored")
	}
}
func TestFailedSendRetries(t *testing.T) {
	s := state{ID: "abc12345", Sent: map[string]bool{}}
	a := arm{Name: "sqqwen", Run: runs[0]}
	e := notify(&s, a, "ERROR exit", func(arm, string) error { return errors.New("fail") })
	if e == nil || terminal(s, a) {
		t.Fatal("failure recorded as sent")
	}
}
func TestCommandTimeout(t *testing.T) {
	_, e := command(50*time.Millisecond, "", "/bin/sleep", "5")
	if !errors.Is(e, context.DeadlineExceeded) {
		t.Fatal(e)
	}
}
func TestInvalidID(t *testing.T) {
	if _, e := observe("bad;rm"); e == nil {
		t.Fatal("unsafe id")
	}
}
