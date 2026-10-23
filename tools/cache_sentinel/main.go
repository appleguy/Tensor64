package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
)

func main() {
	cfg := Config{}
	flag.IntVar(&cfg.BootstrapTokens, "bootstrap-tokens", 0, "expected reuse on a session's first request (0 = none)")
	flag.IntVar(&cfg.MinExpected, "min-expected", 1000, "ignore expectations below this many tokens")
	flag.Float64Var(&cfg.Ratio, "ratio", 0.9, "miss when cached < ratio * expected")
	flag.Float64Var(&cfg.ShrinkTolerance, "shrink-tol", 0.02, "prompt shrinking by more than this fraction is a rewrite, not a miss")
	flag.IntVar(&cfg.NewPromptMax, "new-prompt-max", 200, "cold request matching at most this many tokens of the last state is a new prompt (compaction), not a miss; -1 disables")
	only := flag.String("session", "", "only this session_id")
	fail := flag.Bool("fail", false, "exit 2 when any miss is flagged")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: cache_sentinel [flags] request-log.jsonl ...")
		os.Exit(64)
	}
	s := New(cfg)
	enc := json.NewEncoder(os.Stdout)
	bad := 0
	for _, p := range flag.Args() {
		f, err := os.Open(p)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		b, err := s.Scan(f, *only, func(e Event) { _ = enc.Encode(e) })
		f.Close()
		bad += b
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	ids := make([]string, 0, len(s.PerSession))
	for id := range s.PerSession {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return s.PerSession[ids[i]].MissedTok > s.PerSession[ids[j]].MissedTok })
	for _, id := range ids {
		st := s.PerSession[id]
		if st.Alerts == 0 && *only == "" {
			continue
		}
		fmt.Fprintf(os.Stderr, "%-28s req=%-4d alerts=%-4d missed_tok=%-8d cached/prompt=%.3f rewrites=%d new_prompts=%d\n",
			id, st.Requests, st.Alerts, st.MissedTok, ratio(st.CachedTokens, st.PromptTokens), st.Rewrites, st.NewPrompts)
	}
	t := s.Total
	fmt.Fprintf(os.Stderr, "TOTAL req=%d alerts=%d missed_tok=%d token_hit_rate=%.3f (cached %d / prompt %d) rewrites=%d new_prompts=%d (%d prompt tokens re-read by design) malformed_lines=%d\n",
		t.Requests, t.Alerts, t.MissedTok, ratio(t.CachedTokens, t.PromptTokens), t.CachedTokens, t.PromptTokens, t.Rewrites,
		t.NewPrompts, t.NewPromptTok, bad)
	if *fail && t.Alerts > 0 {
		os.Exit(2)
	}
}

func ratio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}
