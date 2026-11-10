// qa-panel-collect creates unreviewed, evidence-bound open-book candidates.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

type request struct {
	ID        string `json:"id"`
	SourceSHA string `json:"source_sha"`
	Passage   string `json:"passage"`
	Prompt    string `json:"prompt"`
	PromptSHA string `json:"prompt_sha256"`
}
type receipt struct {
	ID            string              `json:"id"`
	PromptSHA     string              `json:"prompt_sha256"`
	RequestSetSHA string              `json:"request_set_sha256"`
	Result        factory.ModelResult `json:"result"`
}
type candidate struct {
	panel.Item
	SourceID          string `json:"source_id,omitempty"`
	Question          string `json:"question,omitempty"`
	Context           string `json:"context,omitempty"`
	Evidence          string `json:"evidence,omitempty"`
	AuthorResponseSHA string `json:"author_response_sha256,omitempty"`
}

var safe = regexp.MustCompile(`^g1-[0-9]+(-w2)?$`)

func lines(path string, fn func([]byte) error) error {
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
func write(path string, v any) error {
	f, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if e != nil {
		return e
	}
	defer f.Close()
	j := json.NewEncoder(f)
	switch x := v.(type) {
	case []candidate:
		for _, a := range x {
			if e = j.Encode(a); e != nil {
				return e
			}
		}
	case []panel.Drop:
		for _, a := range x {
			if e = j.Encode(a); e != nil {
				return e
			}
		}
	default:
		return errors.New("bad output type")
	}
	return nil
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "qa-panel-collect:", e)
		os.Exit(1)
	}
}
func run() error {
	reqfile := flag.String("requests", "", "audited requests")
	root := flag.String("run-root", "", "author root")
	lockfile := flag.String("lockbox", "", "lockbox")
	persona := flag.String("persona", "", "persona spec")
	out := flag.String("out", "", "new private output directory")
	extraOf := flag.String("extra-of", "", "original candidates.jsonl; collect extra windows deduplicated against it")
	flag.Parse()
	if *reqfile == "" || *root == "" || *lockfile == "" || *persona == "" || *out == "" || flag.NArg() != 0 {
		return errors.New("requires --requests --run-root --lockbox --persona --out")
	}
	for _, p := range []string{*reqfile, *root, *out} {
		if e := factory.RequirePrivateOutput(p); e != nil {
			return e
		}
	}
	raw, e := os.ReadFile(*reqfile)
	if e != nil {
		return e
	}
	setSHA := panel.SHA(string(raw))
	lb := []panel.Item{}
	if e = lines(*lockfile, func(b []byte) error {
		var v struct {
			Prompt string `json:"prompt"`
			Answer string `json:"answer"`
		}
		if err := json.Unmarshal(b, &v); err != nil {
			return err
		}
		lb = append(lb, panel.Item{Prompt: v.Prompt, Reference: v.Answer})
		return nil
	}); e != nil {
		return e
	}
	spec, e := os.ReadFile(*persona)
	if e != nil {
		return e
	}
	var candidates []candidate
	var seen []panel.Item
	var drops []panel.Drop
	for _, i := range panel.CorrectnessPersona(panel.SHA(string(spec))) {
		if panel.Duplicate(i, lb) || panel.Duplicate(i, seen) {
			drops = append(drops, panel.Drop{ID: i.ID, Reasons: []string{"duplicate_or_near_duplicate"}})
		} else {
			candidates = append(candidates, candidate{Item: i})
			seen = append(seen, i)
		}
	}
	if *extraOf != "" {
		if e = lines(*extraOf, func(b []byte) error {
			var c candidate
			if err := json.Unmarshal(b, &c); err != nil {
				return err
			}
			q := c.Question
			if q == "" {
				q = c.Prompt
			}
			seen = append(seen, panel.Item{Prompt: strings.TrimSpace(q), Reference: c.Reference})
			return nil
		}); e != nil {
			return e
		}
	}
	n, completed := 0, 0
	err := lines(*reqfile, func(b []byte) error {
		var r request
		if e := json.Unmarshal(b, &r); e != nil {
			return e
		}
		n++
		if !safe.MatchString(r.ID) || panel.SHA(r.Prompt) != r.PromptSHA {
			return errors.New("invalid request")
		}
		rb, e := os.ReadFile(filepath.Join(*root, "units", r.ID, "receipt.json"))
		if errors.Is(e, os.ErrNotExist) {
			drops = append(drops, panel.Drop{ID: r.ID, Reasons: []string{"missing_author_receipt"}})
			return nil
		}
		if e != nil {
			return e
		}
		var rec receipt
		if e = json.Unmarshal(rb, &rec); e != nil {
			return e
		}
		if rec.ID != r.ID || rec.PromptSHA != r.PromptSHA || rec.RequestSetSHA != setSHA || rec.Result.Endpoint != "http://10.0.0.101:19129/v1/chat/completions" {
			return errors.New("author receipt binding mismatch")
		}
		completed++
		pairs, e := panel.DecodePairs([]byte(rec.Result.Response))
		if e != nil {
			drops = append(drops, panel.Drop{ID: r.ID, Reasons: []string{"invalid_response_json_or_schema"}})
			return nil
		}
		for i, p := range pairs {
			id := fmt.Sprintf("%s-%02d", r.ID, i+1)
			if factory.MetadataQuestion(p.Question, p.Answer) {
				drops = append(drops, panel.Drop{ID: id, Reasons: []string{"metadata_question"}})
				continue
			}
			existing := append(append([]panel.Item{}, lb...), seen...)
			item, drop := panel.Validate(id, r.Passage, r.SourceSHA, p, existing)
			if drop != nil {
				drops = append(drops, *drop)
				continue
			}
			ctx, e := panel.Context(r.Passage, p.Evidence)
			if e != nil {
				drops = append(drops, panel.Drop{ID: id, Reasons: []string{e.Error()}})
				continue
			}
			item.Prompt = panel.UserContent(ctx, p.Question)
			if panel.Duplicate(item, existing) {
				drops = append(drops, panel.Drop{ID: id, Reasons: []string{"duplicate_or_near_duplicate_openbook"}})
				continue
			}
			candidates = append(candidates, candidate{item, r.ID, strings.TrimSpace(p.Question), ctx, p.Evidence, panel.SHA(rec.Result.Response)})
			seen = append(seen, panel.Item{Prompt: strings.TrimSpace(p.Question), Reference: item.Reference})
		}
		return nil
	})
	if err != nil {
		return err
	}
	if (*extraOf == "" && n != 240) || n == 0 {
		return errors.New("request set not 240 units")
	}
	if e = os.Mkdir(*out, 0700); e != nil {
		return e
	}
	if e = write(filepath.Join(*out, "candidates.jsonl"), candidates); e != nil {
		return e
	}
	if e = write(filepath.Join(*out, "drops.jsonl"), drops); e != nil {
		return e
	}
	fmt.Printf("requests=%d completed=%d candidates=%d drops=%d (unreviewed; not final)\n", n, completed, len(candidates), len(drops))
	return nil
}
