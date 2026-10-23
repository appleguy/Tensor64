package main

import (
	"strings"
	"testing"
)

func rows(lines ...string) *strings.Reader { return strings.NewReader(strings.Join(lines, "\n")) }

func run(t *testing.T, cfg Config, in string) ([]Event, *Sentinel) {
	t.Helper()
	s := New(cfg)
	var evs []Event
	if _, err := s.Scan(strings.NewReader(in), "", func(e Event) { evs = append(evs, e) }); err != nil {
		t.Fatal(err)
	}
	return evs, s
}

var def = Config{MinExpected: 1000, Ratio: 0.9, ShrinkTolerance: 0.02, NewPromptMax: 200}

func TestHealthySessionNoAlerts(t *testing.T) { // job 22 shape: reuse covers the previous prompt
	evs, _ := run(t, def, `{"session_id":"a","prompt_tokens":12105,"cached_tokens":0}
{"session_id":"a","prompt_tokens":12416,"cached_tokens":12178}
{"session_id":"a","prompt_tokens":14855,"cached_tokens":12545}`)
	if len(evs) != 0 {
		t.Fatalf("want 0 alerts, got %+v", evs)
	}
}

func TestAllColdFollowUpsFlagged(t *testing.T) { // job 21 shape
	evs, s := run(t, def, `{"session_id":"a","prompt_tokens":12105,"cached_tokens":0,"session_restore_mode":"cold","cache_miss_reason":"ssd_prefix_miss"}
{"session_id":"a","prompt_tokens":12431,"cached_tokens":0,"session_restore_mode":"cold","cache_miss_reason":"new_session"}
{"session_id":"a","prompt_tokens":15243,"cached_tokens":0,"session_restore_mode":"cold","cache_miss_reason":"new_session"}`)
	if len(evs) != 2 || evs[0].Missed != 12105 || evs[1].Expected != 12431 || evs[0].MissReason != "new_session" {
		t.Fatalf("unexpected events %+v", evs)
	}
	if s.Total.Alerts != 2 || s.Total.MissedTok != 12105+12431 {
		t.Fatalf("stats %+v", s.Total)
	}
}

func TestShrunkPromptIsRewriteNotMiss(t *testing.T) {
	evs, s := run(t, def, `{"session_id":"a","prompt_tokens":30000,"cached_tokens":0}
{"session_id":"a","prompt_tokens":9000,"cached_tokens":0}`)
	if len(evs) != 0 || s.Total.Rewrites != 1 {
		t.Fatalf("evs=%+v rewrites=%d", evs, s.Total.Rewrites)
	}
}

func TestBootstrapExpectation(t *testing.T) {
	cfg := def
	cfg.BootstrapTokens = 8192
	evs, _ := run(t, cfg, `{"session_id":"a","prompt_tokens":9000,"cached_tokens":0}
{"session_id":"b","prompt_tokens":9000,"cached_tokens":8192}`)
	if len(evs) != 1 || evs[0].Kind != "bootstrap_miss" || evs[0].Session != "a" {
		t.Fatalf("got %+v", evs)
	}
}

func TestNullRowsMalformedAndInterleaving(t *testing.T) {
	s := New(def)
	var evs []Event
	bad, err := s.Scan(rows(
		`{"session_id":null,"prompt_tokens":5000,"cached_tokens":null}`,
		`not json`,
		`{"session_id":"a","prompt_tokens":5000,"cached_tokens":0}`,
		`{"session_id":"b","prompt_tokens":6000,"cached_tokens":0}`,
		`{"session_id":"a","prompt_tokens":5400,"cached_tokens":5000}`,
		`{"session_id":"b","prompt_tokens":6400,"cached_tokens":0}`), "", func(e Event) { evs = append(evs, e) })
	if err != nil || bad != 1 {
		t.Fatalf("bad=%d err=%v", bad, err)
	}
	if len(evs) != 1 || evs[0].Session != "b" || evs[0].Expected != 6000 {
		t.Fatalf("got %+v", evs)
	}
}

func TestBelowMinExpectedIgnored(t *testing.T) {
	evs, _ := run(t, def, `{"session_id":"a","prompt_tokens":500,"cached_tokens":0}
{"session_id":"a","prompt_tokens":600,"cached_tokens":0}`)
	if len(evs) != 0 {
		t.Fatalf("got %+v", evs)
	}
}

func TestCompactionIsNewPromptNotMiss(t *testing.T) { // host reread says only the 149-token template header matched
	evs, s := run(t, def, `{"session_id":"a","prompt_tokens":49541,"cached_tokens":0}
{"session_id":"a","prompt_tokens":58617,"cached_tokens":0,"reread":{"history_matched_tokens":149,"cause":"short_shared_prefix","cause_at_token":149}}
{"session_id":"a","prompt_tokens":60000,"cached_tokens":0,"reread":{"history_matched_tokens":52139,"cause":"history_changed","cause_at_token":52139}}`)
	if len(evs) != 1 || evs[0].Index != 2 || evs[0].Cause != "history_changed" || evs[0].CauseAt != 52139 {
		t.Fatalf("got %+v", evs)
	}
	if s.Total.NewPrompts != 1 || s.Total.NewPromptTok != 58617 {
		t.Fatalf("stats %+v", s.Total)
	}
}
