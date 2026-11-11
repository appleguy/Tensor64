// qa-s2-critic reviews shard 2 author outputs with the production critic prompt
// (prompts/06_critic.md) on W680 Sabi, the owner-approved same-family reviewer
// (selector 2026-11-10, "Sabi reviews Sabi", only after blind calibration passes).
// The bound source is the <<< >>> passage of each unit's audited author prompt.
// A persisted intent without a receipt is held, never silently retried.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

type pair struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	FactUsed string `json:"fact_used,omitempty"`
	Kind     string `json:"kind,omitempty"`
}
type candidate struct {
	CandidateID  string `json:"candidate_id"`
	Question     string `json:"question"`
	Answer       string `json:"answer"`
	FactUsed     string `json:"fact_used,omitempty"`
	Kind         string `json:"kind,omitempty"`
	CandidateSHA string `json:"candidate_sha256"`
}
type review struct {
	CandidateID  string          `json:"candidate_id"`
	CandidateSHA string          `json:"candidate_sha256"`
	Verdict      string          `json:"verdict"`
	Checks       map[string]bool `json:"checks"`
	Scores       map[string]int  `json:"scores"`
	Defects      []string        `json:"defects"`
}
type unit struct {
	ID, Root, Source string
	Candidates       []candidate
}
type receipt struct {
	UnitID                 string              `json:"unit_id"`
	AuthorRoot             string              `json:"author_root"`
	PromptSHA              string              `json:"prompt_sha256"`
	Candidates             []candidate         `json:"candidates"`
	Reviews                []review            `json:"reviews"`
	Result                 factory.ModelResult `json:"result"`
	RequestStartedUnixNano int64               `json:"request_started_unix_nano"`
	RequestEndedUnixNano   int64               `json:"request_ended_unix_nano"`
}

var checks = []string{"grounded", "complete_claim_coverage", "answers_question", "short_and_clear", "persona_consistent", "public_safe", "no_hidden_context", "not_duplicate"}

func source(prompt string) (string, error) {
	var blocks []string
	for rest := prompt; ; {
		i := strings.Index(rest, "\n<<<\n")
		if i < 0 {
			break
		}
		rest = rest[i+5:]
		j := strings.Index(rest, "\n>>>")
		if j < 0 {
			return "", errors.New("unterminated <<< block")
		}
		blocks = append(blocks, rest[:j])
		rest = rest[j+4:]
	}
	if len(blocks) == 0 {
		return "", errors.New("author prompt has no <<< >>> source block")
	}
	return strings.Join(blocks, "\n\n"), nil
}

func loadUnit(root, id string) (unit, error) {
	dir := filepath.Join(root, "units", id)
	var r struct {
		UnitID string              `json:"unit_id"`
		Result factory.ModelResult `json:"result"`
	}
	b, e := os.ReadFile(filepath.Join(dir, "receipt.json"))
	if e != nil {
		return unit{}, e
	}
	if e = json.Unmarshal(b, &r); e != nil || r.UnitID != id {
		return unit{}, fmt.Errorf("%s: receipt binding", id)
	}
	var out struct {
		Pairs []pair `json:"pairs"`
	}
	if e = json.Unmarshal([]byte(r.Result.Response), &out); e != nil || len(out.Pairs) == 0 {
		return unit{}, fmt.Errorf("%s: author response has no pairs", id)
	}
	p, e := os.ReadFile(filepath.Join(dir, "prompt.txt"))
	if e != nil {
		return unit{}, e
	}
	src, e := source(string(p))
	if e != nil {
		return unit{}, fmt.Errorf("%s: %w", id, e)
	}
	u := unit{ID: id, Root: root, Source: src}
	for i, x := range out.Pairs {
		c := candidate{CandidateID: fmt.Sprintf("%s-%02d", id, i+1), Question: x.Question, Answer: x.Answer, FactUsed: x.FactUsed, Kind: x.Kind}
		raw, _ := json.Marshal(c)
		c.CandidateSHA = panel.SHA(string(raw))
		u.Candidates = append(u.Candidates, c)
	}
	return u, nil
}

func parseReviews(s string, cs []candidate) ([]review, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(s, "```json"), "```"), "```")
	var out struct {
		Reviews []review `json:"reviews"`
	}
	if e := json.Unmarshal([]byte(strings.TrimSpace(s)), &out); e != nil {
		return nil, e
	}
	want := map[string]string{}
	for _, c := range cs {
		want[c.CandidateID] = c.CandidateSHA
	}
	seen := map[string]bool{}
	for _, r := range out.Reviews {
		if want[r.CandidateID] == "" || seen[r.CandidateID] || r.CandidateSHA != want[r.CandidateID] {
			return nil, fmt.Errorf("unknown, duplicate or stale review %q", r.CandidateID)
		}
		seen[r.CandidateID] = true
		if r.Verdict != "accept" && r.Verdict != "repair" && r.Verdict != "reject" {
			return nil, fmt.Errorf("%s: bad verdict", r.CandidateID)
		}
		if len(r.Checks) != len(checks) || len(r.Scores) != 4 || r.Defects == nil {
			return nil, fmt.Errorf("%s: missing checks, scores or defects", r.CandidateID)
		}
		all := true
		for _, k := range checks {
			v, ok := r.Checks[k]
			if !ok {
				return nil, fmt.Errorf("%s: missing check %s", r.CandidateID, k)
			}
			all = all && v
		}
		low := false
		for _, k := range []string{"correctness", "coherence", "usefulness", "voice"} {
			v, ok := r.Scores[k]
			if !ok || v < 0 || v > 4 {
				return nil, fmt.Errorf("%s: bad score %s", r.CandidateID, k)
			}
			low = low || v < 3
		}
		if r.Verdict == "accept" && (!all || low || len(r.Defects) > 0) {
			return nil, fmt.Errorf("%s: accept contradicts rubric", r.CandidateID)
		}
	}
	if len(seen) != len(cs) {
		return nil, errors.New("every candidate needs a review")
	}
	return out.Reviews, nil
}

func writeNew(path string, data []byte) error {
	f, e := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if e != nil {
		return e
	}
	defer f.Close()
	if _, e = f.Write(data); e != nil {
		return e
	}
	return f.Sync()
}

func review1(out, header string, u unit, inv factory.ModelInvoker, timeout time.Duration) (*receipt, bool, error) {
	dir := filepath.Join(out, "units", u.ID)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return nil, false, e
	}
	cands, _ := json.Marshal(u.Candidates)
	prompt := header + "\n\n# BOUND SOURCES\n" + u.Source + "\n\n# CANDIDATES WITH HASHES\n" + string(cands) + "\n"
	sha := panel.SHA(prompt)
	done := filepath.Join(dir, "receipt.json")
	if b, e := os.ReadFile(done); e == nil {
		var x receipt
		if json.Unmarshal(b, &x) != nil || x.UnitID != u.ID || x.PromptSHA != sha {
			return nil, false, errors.New("receipt binding mismatch")
		}
		return &x, true, nil
	} else if !errors.Is(e, os.ErrNotExist) {
		return nil, false, e
	}
	intent, _ := json.Marshal(map[string]string{"unit_id": u.ID, "author_root": u.Root, "prompt_sha256": sha, "model": "local/w680-sabi-noema", "role": "critic"})
	if e := writeNew(filepath.Join(dir, "intent.json"), append(intent, '\n')); e != nil {
		return nil, false, fmt.Errorf("intent exists or cannot persist; held: %w", e)
	}
	_ = writeNew(filepath.Join(dir, "prompt.txt"), []byte(prompt))
	req := factory.ModelRequest{Model: "local/w680-sabi-noema", Route: "local/w680-sabi", Family: "qwen", Role: "critic", AuthorFamily: "qwen", AuthorModel: "local/w680-sabi-noema", Prompt: prompt, WorkingDirectory: dir, SchemaPath: filepath.Join(dir, "schema.json"), ResponsePath: filepath.Join(dir, "response.json"), FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	requestStarted := time.Now().UnixNano()
	result, e := inv.Invoke(ctx, req)
	requestEnded := time.Now().UnixNano()
	if e != nil {
		msg, _ := json.Marshal(map[string]any{"error": e.Error(), "state": "held_unknown_or_failed", "request_started_unix_nano": requestStarted, "request_ended_unix_nano": requestEnded})
		_ = writeNew(filepath.Join(dir, "held.json"), append(msg, '\n'))
		return nil, false, e
	}
	rs, e := parseReviews(result.Response, u.Candidates)
	if e != nil {
		raw, _ := json.Marshal(map[string]any{"error": e.Error(), "result": result, "request_started_unix_nano": requestStarted, "request_ended_unix_nano": requestEnded})
		_ = writeNew(filepath.Join(dir, "invalid.json"), append(raw, '\n'))
		return nil, false, fmt.Errorf("invalid review: %w", e)
	}
	x := receipt{UnitID: u.ID, AuthorRoot: u.Root, PromptSHA: sha, Candidates: u.Candidates, Reviews: rs, Result: result, RequestStartedUnixNano: requestStarted, RequestEndedUnixNano: requestEnded}
	raw, _ := json.Marshal(x)
	return &x, false, writeNew(done, append(raw, '\n'))
}

func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "qa-s2-critic:", e)
		os.Exit(1)
	}
}

func run() error {
	critic := flag.String("critic-prompt", "", "prompts/06_critic.md")
	persona := flag.String("persona", "", "PERSONA.md")
	extra := flag.String("extra", "", "optional directive file appended to the critic prompt (calibrated retry directive)")
	out := flag.String("out-root", "", "private review root")
	slots := flag.Int("slots", 2, "concurrent Sabi critic calls")
	timeout := flag.Duration("timeout", 25*time.Minute, "maximum time per critic request")
	flag.Parse()
	if *critic == "" || *persona == "" || *out == "" || flag.NArg() == 0 || *slots < 1 || *slots > 8 || *timeout <= 0 {
		return errors.New("usage: qa-s2-critic --critic-prompt F --persona F --out-root D ROOT=UNIT_PREFIX...")
	}
	c, e := os.ReadFile(*critic)
	if e != nil {
		return e
	}
	p, e := os.ReadFile(*persona)
	if e != nil {
		return e
	}
	header := string(c)
	if *extra != "" {
		x, e := os.ReadFile(*extra)
		if e != nil {
			return e
		}
		header += "\n" + string(x)
	}
	header += "\n\n# PERSONA\n" + string(p)
	var units []unit
	for _, arg := range flag.Args() {
		root, prefix, ok := strings.Cut(arg, "=")
		if !ok {
			return fmt.Errorf("argument %q is not ROOT=UNIT_PREFIX", arg)
		}
		ents, e := os.ReadDir(filepath.Join(root, "units"))
		if e != nil {
			return e
		}
		for _, d := range ents {
			if d.IsDir() && strings.HasPrefix(d.Name(), prefix) {
				u, e := loadUnit(root, d.Name())
				if e != nil {
					return e
				}
				units = append(units, u)
			}
		}
	}
	if e = factory.RequirePrivateOutput(*out); e != nil {
		return e
	}
	if e = os.MkdirAll(*out, 0700); e != nil {
		return e
	}
	lock, e := os.OpenFile(filepath.Join(*out, "run.lock"), os.O_CREATE|os.O_RDWR, 0600)
	if e != nil {
		return e
	}
	defer lock.Close()
	if e = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); e != nil {
		return errors.New("another critic owns the review root")
	}
	if e = os.Setenv("T64_SABI_SLOTS", fmt.Sprint(*slots)); e != nil {
		return e
	}
	inv := factory.LocalChatInvoker{PoolDir: factory.DefaultLocalPool}
	jobs := make(chan unit)
	var wg sync.WaitGroup
	var mu sync.Mutex
	held := 0
	var done []*receipt
	for i := 0; i < *slots; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for u := range jobs {
				r, old, e := review1(*out, header, u, inv, *timeout)
				mu.Lock()
				if e != nil {
					held++
					fmt.Printf("%s held: %v\n", u.ID, e)
				} else {
					done = append(done, r)
					if !old {
						fmt.Printf("%s reviewed\n", u.ID)
					}
				}
				mu.Unlock()
			}
		}()
	}
	for _, u := range units {
		jobs <- u
	}
	close(jobs)
	wg.Wait()
	sort.Slice(done, func(i, j int) bool { return done[i].UnitID < done[j].UnitID })
	f, e := os.Create(filepath.Join(*out, "kept.jsonl"))
	if e != nil {
		return e
	}
	w := bufio.NewWriter(f)
	counts := map[string]int{}
	for _, r := range done {
		byID := map[string]candidate{}
		for _, c := range r.Candidates {
			byID[c.CandidateID] = c
		}
		for _, v := range r.Reviews {
			counts[v.Verdict]++
			if v.Verdict == "accept" {
				row, _ := json.Marshal(map[string]any{"candidate": byID[v.CandidateID], "unit_id": r.UnitID, "author_root": r.AuthorRoot, "scores": v.Scores, "review_class": "same-family", "reviewer": "local/w680-sabi-noema"})
				fmt.Fprintln(w, string(row))
			}
		}
	}
	if e = w.Flush(); e != nil {
		return e
	}
	if e = f.Close(); e != nil {
		return e
	}
	fmt.Printf("units=%d reviewed=%d held=%d accept=%d repair=%d reject=%d\n", len(units), len(done), held, counts["accept"], counts["repair"], counts["reject"])
	if held > 0 {
		return errors.New("one or more units held")
	}
	return nil
}
