package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

func TestEventsAndIdempotence(t *testing.T) {
	cases := []struct {
		a        arm
		deadline bool
		want     string
	}{{arm{Status: "SUCCESS"}, false, "END SUCCESS"}, {arm{Status: "ERROR rc=1"}, false, "ERROR exit"}, {arm{Status: "RUNNING"}, false, "ERROR dead process"}, {arm{Status: "RUNNING", Live: true}, false, ""}, {arm{Status: "WAITING"}, true, "ERROR deadline"}}
	for _, c := range cases {
		if got := event(c.a, c.deadline); got != c.want {
			t.Fatalf("got %q want %q", got, c.want)
		}
	}
	s := state{Sent: map[string]string{}}
	calls := 0
	sender := func(arm, string) error { calls++; return nil }
	a := arm{Name: "sqqwen"}
	for i := 0; i < 2; i++ {
		if e := notify(&s, a, "ERROR exit", sender); e != nil {
			t.Fatal(e)
		}
	}
	if calls != 1 {
		t.Fatal(calls)
	}
}
func TestCommandTimeout(t *testing.T) {
	_, e := command(20*time.Millisecond, "", "sleep", "1")
	if e != context.DeadlineExceeded {
		t.Fatal(e)
	}
}

func TestDurableDedupAndRetry(t *testing.T) {
	path := t.TempDir() + "/state.json"
	s := state{Sent: map[string]string{}}
	a := arm{Name: "sqnemo", Run: "t19v2.sqnemo.seed19.test", Status: "ERROR rc=1"}
	calls := 0
	sender := func(got arm, message string) error {
		calls++
		if got.Run != a.Run || got.Status != a.Status || message != "ERROR exit" {
			t.Fatal(got, message)
		}
		if calls == 1 {
			return fmt.Errorf("transport")
		}
		return nil
	}
	if notify(&s, a, "ERROR exit", sender) == nil {
		t.Fatal("failed delivery accepted")
	}
	if err := notify(&s, a, "ERROR exit", sender); err != nil {
		t.Fatal(err)
	}
	if err := save(path, s); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var restored state
	if err = json.Unmarshal(b, &restored); err != nil {
		t.Fatal(err)
	}
	if err = notify(&restored, a, "ERROR exit", sender); err != nil || calls != 2 {
		t.Fatal(err, calls)
	}
}
func TestRealTwentySecondTimeout(t *testing.T) {
	start := time.Now()
	_, err := command(20*time.Second, "", "sleep", "25")
	elapsed := time.Since(start)
	if err != context.DeadlineExceeded || elapsed < 19*time.Second || elapsed > 23*time.Second {
		t.Fatal(err, elapsed)
	}
}

func TestRetainedDeadPane(t *testing.T) {
	for _, tc := range []struct {
		pane    string
		process int
		want    string
	}{
		{"123 1", 0, "dead"}, {"123 0", 1, "dead"}, {"123 0", 0, "live"}, {"123 0\n124 0", 0, "dead"},
	} {
		script := fmt.Sprintf("tmux() { printf '%%s\\n' %q; }; kill() { return %d; };\n", tc.pane, tc.process) + paneFn + "if pane_live fixture; then echo live; else echo dead; fi\n"
		out, err := command(time.Second, script, "bash", "-s")
		if err != nil || strings.TrimSpace(string(out)) != tc.want {
			t.Fatalf("pane=%q got=%q err=%v", tc.pane, out, err)
		}
	}
}
func TestRunIDDedup(t *testing.T) {
	s := state{Sent: map[string]string{}}
	calls := 0
	sender := func(arm, string) error { calls++; return nil }
	for _, run := range []string{"run1", "run1", "run2"} {
		if err := notify(&s, arm{Name: "sqqwen", Run: run}, "ERROR exit", sender); err != nil {
			t.Fatal(err)
		}
	}
	if calls != 2 {
		t.Fatal(calls)
	}
}

func TestAlertPaths(t *testing.T) {
	cases := []struct {
		a                  arm
		expired            bool
		override, expected string
	}{
		{arm{Name: "sqqwen", Run: "r1", Status: "SUCCESS"}, false, "", "END SUCCESS"},
		{arm{Name: "sqnemo", Run: "r2", Status: "ERROR rc=1"}, false, "", "ERROR exit"},
		{arm{Name: "sqqwen", Run: "r1", Status: "REMOTE_ERROR"}, false, "ERROR remote observation", "ERROR remote observation"},
		{arm{Name: "sqnemo", Run: "r2", Status: "RUNNING", Live: true}, true, "", "ERROR deadline"},
	}
	s := state{Sent: map[string]string{}}
	for _, tc := range cases {
		msg := tc.override
		if msg == "" {
			msg = event(tc.a, tc.expired)
		}
		delivered := false
		if err := notify(&s, tc.a, msg, func(a arm, m string) error {
			delivered = true
			if a.Name != tc.a.Name || a.Run != tc.a.Run || a.Status != tc.a.Status || m != tc.expected {
				t.Fatal(a, m)
			}
			return nil
		}); err != nil || !delivered {
			t.Fatal(err, delivered)
		}
	}
}

func TestBoundedRetries(t *testing.T) {
	calls := 0
	err := retry(3, 0, func() error {
		calls++
		if calls < 3 {
			return fmt.Errorf("temporary")
		}
		return nil
	})
	if err != nil || calls != 3 {
		t.Fatal(err, calls)
	}
	calls = 0
	err = retry(3, 0, func() error { calls++; return fmt.Errorf("failure") })
	if err == nil || calls != 3 {
		t.Fatal(err, calls)
	}
}
