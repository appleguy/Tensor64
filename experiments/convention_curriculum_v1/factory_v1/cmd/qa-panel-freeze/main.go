// qa-panel-freeze only publishes candidates with bound cross-family verdicts.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

type candidate struct {
	panel.Item
	SourceID          string `json:"source_id"`
	Question          string `json:"question"`
	Context           string `json:"context"`
	Evidence          string `json:"evidence"`
	AuthorResponseSHA string `json:"author_response_sha256"`
}
type verdict struct {
	Entailed   *bool `json:"entailed"`
	Answerable *bool `json:"answerable"`
	Meaningful *bool `json:"meaningful"`
}
type receipt struct {
	ID           string              `json:"id"`
	CandidateSHA string              `json:"candidate_sha256"`
	PromptSHA    string              `json:"prompt_sha256"`
	Result       factory.ModelResult `json:"result"`
	Verdict      verdict             `json:"verdict"`
}

func each(path string, fn func([]byte) error) error {
	f, e := os.Open(path)
	if e != nil {
		return e
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	s.Buffer(make([]byte, 4096), 16*1024*1024)
	for s.Scan() {
		if e = fn(s.Bytes()); e != nil {
			return e
		}
	}
	return s.Err()
}
func write(path string, b []byte) error {
	f, e := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if e != nil {
		return e
	}
	defer f.Close()
	if _, e = f.Write(b); e != nil {
		return e
	}
	return f.Sync()
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "qa-panel-freeze:", e)
		os.Exit(1)
	}
}
func run() error {
	cand := flag.String("candidates", "", "collected candidates")
	review := flag.String("review-root", "", "critic root")
	lock := flag.String("lockbox", "", "lockbox jsonl")
	requests := flag.String("requests", "", "audited requests")
	author := flag.String("author-root", "", "author root")
	extraRequests := flag.String("extra-requests", "", "second window requests")
	extraAuthor := flag.String("extra-author-root", "", "second window author root")
	out := flag.String("out", "", "new correctness panel directory")
	short := flag.Bool("allow-shortfall", false, "freeze fewer than 600 only after additional windows have been exhausted")
	flag.Parse()
	if *cand == "" || *review == "" || *lock == "" || *requests == "" || *author == "" || *out == "" || flag.NArg() != 0 {
		return errors.New("all paths required")
	}
	for _, p := range []string{*cand, *review, *requests, *author, *out} {
		if e := factory.RequirePrivateOutput(p); e != nil {
			return e
		}
	}
	if (*extraRequests == "") != (*extraAuthor == "") {
		return errors.New("both extra paths required")
	}
	if *extraRequests != "" {
		for _, p := range []string{*extraRequests, *extraAuthor} {
			if e := factory.RequirePrivateOutput(p); e != nil {
				return e
			}
		}
	}
	reqbytes, e := os.ReadFile(*requests)
	if e != nil {
		return e
	}
	reqSHA := panel.SHA(string(reqbytes))
	docs := map[string]bool{}
	passages := map[string]string{}
	sources := map[string]string{}
	responses := map[string]string{}
	loadRequests := func(path, root, setSHA string) error {
		return each(path, func(b []byte) error {
			var r struct {
				ID        string `json:"id"`
				PromptSHA string `json:"prompt_sha256"`
				Passage   string `json:"passage"`
				SourceSHA string `json:"source_sha"`
			}
			if e := json.Unmarshal(b, &r); e != nil {
				return e
			}
			if r.ID == "" || docs[r.ID] || strings.ContainsAny(r.ID, "/\\") {
				return errors.New("invalid request ID")
			}
			docs[r.ID] = true
			passages[r.ID] = r.Passage
			sources[r.ID] = r.SourceSHA
			rb, e := os.ReadFile(filepath.Join(root, "units", r.ID, "receipt.json"))
			if e != nil {
				return fmt.Errorf("author receipt %s missing", r.ID)
			}
			var ar struct {
				ID        string              `json:"id"`
				PromptSHA string              `json:"prompt_sha256"`
				SetSHA    string              `json:"request_set_sha256"`
				Result    factory.ModelResult `json:"result"`
			}
			if e = json.Unmarshal(rb, &ar); e != nil {
				return e
			}
			if ar.ID != r.ID || ar.PromptSHA != r.PromptSHA || ar.SetSHA != setSHA || ar.Result.Endpoint != "http://10.0.0.101:19129/v1/chat/completions" {
				return errors.New("invalid author receipt")
			}
			responses[r.ID] = ar.Result.Response
			return nil
		})
	}
	if e = loadRequests(*requests, *author, reqSHA); e != nil {
		return e
	}
	if len(docs) != 240 {
		return errors.New("expected 240 completed author units")
	}
	extraCount := 0
	if *extraRequests != "" {
		raw, err := os.ReadFile(*extraRequests)
		if err != nil {
			return err
		}
		if err = loadRequests(*extraRequests, *extraAuthor, panel.SHA(string(raw))); err != nil {
			return err
		}
		extraCount = len(docs) - 240
	}
	lb := []panel.Item{}
	lockDocs := map[string]bool{}
	if e = each(*lock, func(b []byte) error {
		var x struct {
			Prompt string `json:"prompt"`
			Answer string `json:"answer"`
			Source string `json:"source"`
		}
		if e := json.Unmarshal(b, &x); e != nil {
			return e
		}
		lb = append(lb, panel.Item{Prompt: x.Prompt, Reference: x.Answer})
		lockDocs[x.Source] = true
		return nil
	}); e != nil {
		return e
	}
	overlap := 0
	for id := range docs {
		if !strings.HasSuffix(id, "-w2") && lockDocs[id] {
			overlap++
		}
	}
	var rows []panel.Item
	var seen []panel.Item
	counts := map[string]int{}
	ids := map[string]bool{}
	reject := 0
	if e = each(*cand, func(b []byte) error {
		var c candidate
		if e := json.Unmarshal(b, &c); e != nil {
			return e
		}
		if c.ID == "" || ids[c.ID] || c.SourceSHA == "" {
			return errors.New("invalid candidate identity")
		}
		ids[c.ID] = true
		rawQuestion := c.Question
		if c.Category == "facts" || c.Category == "names_numbers" {
			if !docs[c.SourceID] || rawQuestion == "" || c.Context == "" || c.Evidence == "" || c.SourceSHA != sources[c.SourceID] || c.AuthorResponseSHA != panel.SHA(responses[c.SourceID]) || !strings.Contains(c.Context, c.Evidence) || c.Prompt != panel.UserContent(c.Context, rawQuestion) {
				return errors.New("invalid open-book binding")
			}
			var ordinal int
			if _, err := fmt.Sscanf(strings.TrimPrefix(c.ID, c.SourceID+"-"), "%d", &ordinal); err != nil || ordinal < 1 {
				return errors.New("invalid candidate ordinal")
			}
			pairs, err := panel.DecodePairs([]byte(responses[c.SourceID]))
			if err != nil || ordinal > len(pairs) {
				return errors.New("invalid author response")
			}
			pair := pairs[ordinal-1]
			item, drop := panel.Validate(c.ID, passages[c.SourceID], c.SourceSHA, pair, nil)
			window, ctxerr := panel.Context(passages[c.SourceID], pair.Evidence)
			if drop != nil || ctxerr != nil || item.Reference != c.Reference || item.Category != c.Category || strings.TrimSpace(pair.Question) != c.Question || pair.Evidence != c.Evidence || window != c.Context {
				return errors.New("candidate differs from authored source evidence")
			}
			rb, e := os.ReadFile(filepath.Join(*review, "units", c.ID, "receipt.json"))
			if e != nil {
				return fmt.Errorf("critic receipt missing: %s", c.ID)
			}
			var r receipt
			if e = json.Unmarshal(rb, &r); e != nil {
				return e
			}
			if r.ID != c.ID || r.CandidateSHA != panel.SHA(string(b)) || r.Result.Model != "local/deepseek-v4.1-flash-maya-s-4090" || r.Verdict.Entailed == nil || r.Verdict.Answerable == nil || r.Verdict.Meaningful == nil {
				return errors.New("critic receipt binding mismatch")
			}
			var actual verdict
			if err := json.Unmarshal([]byte(r.Result.Response), &actual); err != nil || actual.Entailed == nil || actual.Answerable == nil || actual.Meaningful == nil || *actual.Meaningful != *r.Verdict.Meaningful || *actual.Entailed != *r.Verdict.Entailed || *actual.Answerable != *r.Verdict.Answerable {
				return errors.New("critic verdict differs from response")
			}
			if !*r.Verdict.Entailed || !*r.Verdict.Answerable || !*r.Verdict.Meaningful {
				reject++
				return nil
			}
		} else if c.Category != "persona" && c.Category != "greeting" {
			return errors.New("unknown category")
		}
		raw := c.Item
		if rawQuestion != "" {
			raw.Prompt = rawQuestion
		}
		if panel.Duplicate(raw, lb) || panel.Duplicate(raw, seen) || panel.Duplicate(c.Item, lb) {
			reject++
			return nil
		}
		rows = append(rows, c.Item)
		seen = append(seen, raw)
		counts[c.Category]++
		return nil
	}); e != nil {
		return e
	}
	if len(rows) < 600 && !*short {
		return fmt.Errorf("only %d rows; additional windows or explicit shortfall required", len(rows))
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	for _, r := range rows {
		if e = enc.Encode(r); e != nil {
			return e
		}
	}
	sha := panel.SHA(buf.String())
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var summary []string
	for _, k := range keys {
		summary = append(summary, fmt.Sprintf("%s=%d", k, counts[k]))
	}
	note := fmt.Sprintf("# Correctness panel\n\nSHA-256: `%s`\n\nCounts: %s; total=%d; critic/screen rejects=%d.\n\nFact sources: P1 EVAL manifest and source byte spans, admitted UNCLEAN; persona source: `experiments/convention_curriculum_v1/PERSONA.md`. The 240 planned documents include %d tokenizer-lockbox source IDs; document reuse is evaluation-only. Source family and >=0.8 whole-document 13-word shingle checks found zero overlaps with checked P1 TRAIN, replay and shard-1 sources; 568 CE source units resolved with zero EVAL family/ID overlap. Shorter and semantic training overlap are not ruled out. Prompts and references were screened against the selection lockbox and each other with exact token normalization, >=0.8 token-set similarity, and one-character short-string matching (6–40 runes).\n\nFacts are open-book: native USER-turn content includes a <=120-word sentence-aligned evidence window; inference wraps it using `experiments/g2b_sft_design/templates.py`. Author: W680 Sabi-Noema (`http://10.0.0.101:19129/v1`), original audited request set SHA `%s`; second non-overlapping windows: %d; critic: DeepSeek 4090. Story continuations were skipped.\n", sha, strings.Join(summary, ", "), len(rows), reject, overlap, reqSHA, extraCount)
	if e = os.Mkdir(*out, 0700); e != nil {
		return e
	}
	if e = write(filepath.Join(*out, "panel.jsonl"), buf.Bytes()); e != nil {
		return e
	}
	if e = write(filepath.Join(*out, "NOTE.md"), []byte(note)); e != nil {
		return e
	}
	fmt.Printf("count=%d sha256=%s rejects=%d\n", len(rows), sha, reject)
	return nil
}
