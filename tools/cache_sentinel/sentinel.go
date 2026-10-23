// Package main: prefix-cache sentinel (log mode). For each chat request it compares the cached prompt tokens the host
// reported with the tokens it should have reused, and flags a miss. Spec: docs/research_notes/2026-10-23_prefix_cache_plan_v1.md.
package main

import (
	"bufio"
	"encoding/json"
	"io"
)

// Row is the subset of an MTPLX request-log row the sentinel reads. Pointer fields are nil on non-chat or rejected rows.
type Row struct {
	SessionID  *string  `json:"session_id"`
	Prompt     *int     `json:"prompt_tokens"`
	Cached     *int     `json:"cached_tokens"`
	Mode       string   `json:"session_restore_mode"`
	MissReason *string  `json:"cache_miss_reason"`
	LiveMiss   *string  `json:"live_frontier_miss_reason"`
	TTFT       *float64 `json:"ttft_s"`
	Reread     *Reread  `json:"reread"`
}

// Reread is the host's own explanation of how much of the previous state the request matched.
type Reread struct {
	Matched   *int    `json:"history_matched_tokens"`
	Cause     *string `json:"cause"`
	CauseAt   *int    `json:"cause_at_token"`
	Recompute *int    `json:"recompute_tokens"`
}

type Config struct {
	BootstrapTokens int     // expected reuse on the first request of a session (0 = no expectation)
	MinExpected     int     // ignore expectations below this many tokens
	Ratio           float64 // miss when cached < Ratio * expected
	ShrinkTolerance float64 // prompt < prev*(1-tol) counts as a context rewrite, not a miss
	NewPromptMax    int     // matched <= this many tokens (chat-template header only) = a different prompt, e.g. compaction
}

// Event is one flagged miss. The cache_read field uses the OpenTelemetry GenAI attribute name.
type Event struct {
	Session    string  `json:"session_id"`
	Index      int     `json:"index_in_session"`
	Kind       string  `json:"kind"` // "miss" or "bootstrap_miss"
	Prompt     int     `json:"gen_ai.usage.input_tokens"`
	CacheRead  int     `json:"gen_ai.usage.cache_read.input_tokens"`
	Expected   int     `json:"expected_cached_tokens"`
	Missed     int     `json:"missed_tokens"`
	Mode       string  `json:"session_restore_mode"`
	MissReason string  `json:"cache_miss_reason,omitempty"`
	LiveMiss   string  `json:"live_frontier_miss_reason,omitempty"`
	TTFT       float64 `json:"ttft_s,omitempty"`
	Cause      string  `json:"reread_cause,omitempty"`
	CauseAt    int     `json:"reread_cause_at_token,omitempty"`
	Matched    int     `json:"history_matched_tokens"`
}

type Stats struct {
	Requests, Rewrites, Alerts int
	NewPrompts, NewPromptTok   int // cold requests whose prompt shares only the template header with the last state
	PromptTokens, CachedTokens int
	ExpectedTokens, MissedTok  int
}

type sess struct{ prev, n int }

type Sentinel struct {
	cfg        Config
	state      map[string]*sess
	PerSession map[string]*Stats
	Total      Stats
}

func New(cfg Config) *Sentinel {
	return &Sentinel{cfg: cfg, state: map[string]*sess{}, PerSession: map[string]*Stats{}}
}

// Observe feeds one row in log order. It returns a non-nil Event when a miss is flagged.
func (s *Sentinel) Observe(r Row) *Event {
	if r.SessionID == nil || r.Prompt == nil || r.Cached == nil {
		return nil
	}
	id, pt, ct := *r.SessionID, *r.Prompt, *r.Cached
	st := s.state[id]
	if st == nil {
		st = &sess{}
		s.state[id] = st
	}
	ps := s.PerSession[id]
	if ps == nil {
		ps = &Stats{}
		s.PerSession[id] = ps
	}
	expected, kind := 0, "miss"
	switch {
	case st.n == 0:
		expected, kind = s.cfg.BootstrapTokens, "bootstrap_miss"
	case float64(pt) < float64(st.prev)*(1-s.cfg.ShrinkTolerance):
		ps.Rewrites++
		s.Total.Rewrites++
	default:
		expected = st.prev
	}
	idx := st.n
	st.n++
	st.prev = pt
	matched := -1
	if r.Reread != nil && r.Reread.Matched != nil {
		matched = *r.Reread.Matched
	}
	var ev *Event
	for _, t := range []*Stats{ps, &s.Total} {
		t.Requests++
		t.PromptTokens += pt
		t.CachedTokens += ct
		if expected >= s.cfg.MinExpected {
			t.ExpectedTokens += expected
		}
	}
	if expected >= s.cfg.MinExpected && float64(ct) < s.cfg.Ratio*float64(expected) {
		if matched >= 0 && matched <= s.cfg.NewPromptMax && ct == 0 {
			// not an extension of the previous state (compaction or a new system prompt): expected cold, not a fault
			for _, t := range []*Stats{ps, &s.Total} {
				t.NewPrompts++
				t.NewPromptTok += pt
			}
			return nil
		}
		e := Event{Session: id, Index: idx, Kind: kind, Prompt: pt, CacheRead: ct, Expected: expected,
			Missed: expected - ct, Mode: r.Mode, Matched: matched}
		if r.Reread != nil {
			if r.Reread.Cause != nil {
				e.Cause = *r.Reread.Cause
			}
			if r.Reread.CauseAt != nil {
				e.CauseAt = *r.Reread.CauseAt
			}
		}
		if r.MissReason != nil {
			e.MissReason = *r.MissReason
		}
		if r.LiveMiss != nil {
			e.LiveMiss = *r.LiveMiss
		}
		if r.TTFT != nil {
			e.TTFT = *r.TTFT
		}
		for _, t := range []*Stats{ps, &s.Total} {
			t.Alerts++
			t.MissedTok += e.Missed
		}
		ev = &e
	}
	return ev
}

// Scan reads JSONL rows, skipping malformed lines, and calls emit for each flagged miss. Returns the malformed count.
func (s *Sentinel) Scan(in io.Reader, only string, emit func(Event)) (bad int, err error) {
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		var r Row
		if json.Unmarshal(sc.Bytes(), &r) != nil {
			bad++
			continue
		}
		if only != "" && (r.SessionID == nil || *r.SessionID != only) {
			continue
		}
		if ev := s.Observe(r); ev != nil {
			emit(*ev)
		}
	}
	return bad, sc.Err()
}
