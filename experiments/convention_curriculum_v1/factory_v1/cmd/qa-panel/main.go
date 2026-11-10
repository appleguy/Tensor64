// qa-panel prepares evaluation-only authoring requests; it never invokes models.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

type request struct {
	ID           string `json:"id"`
	SourceSHA    string `json:"source_sha"`
	SourceFamily string `json:"source_family"`
	Topic        string `json:"topic"`
	Passage      string `json:"passage"`
	Prompt       string `json:"prompt"`
	PromptSHA    string `json:"prompt_sha256"`
	TemplateSHA  string `json:"template_sha256"`
	PlanSHA      string `json:"plan_sha256"`
}

func jsonl(path string, rows any) error {
	f, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if e != nil {
		return e
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	switch data := rows.(type) {
	case []request:
		for _, r := range data {
			if e = enc.Encode(r); e != nil {
				return e
			}
		}
	case []panel.Item:
		for _, r := range data {
			if e = enc.Encode(r); e != nil {
				return e
			}
		}
	case []panel.Drop:
		for _, r := range data {
			if e = enc.Encode(r); e != nil {
				return e
			}
		}
	default:
		return errors.New("unsupported JSONL type")
	}
	return nil
}
func lockbox(path string) ([]panel.Item, error) {
	f, e := os.Open(path)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 4096), 1024*1024)
	var items []panel.Item
	for sc.Scan() {
		var row struct {
			Prompt string `json:"prompt"`
			Answer string `json:"answer"`
		}
		if e = json.Unmarshal(sc.Bytes(), &row); e != nil {
			return nil, e
		}
		items = append(items, panel.Item{Prompt: row.Prompt, Reference: row.Answer})
	}
	return items, sc.Err()
}
func main() {
	if e := run(os.Args[1:]); e != nil {
		fmt.Fprintln(os.Stderr, "qa-panel:", e)
		os.Exit(1)
	}
}
func run(args []string) error {
	if len(args) > 0 && args[0] == "validate" {
		return validate(args[1:])
	}
	if len(args) == 0 || args[0] != "prepare" {
		return errors.New("usage: qa-panel prepare --plans DIR --template FILE --persona FILE --lockbox FILE --out NEW_DIR")
	}
	fs := flag.NewFlagSet("prepare", flag.ContinueOnError)
	plans := fs.String("plans", "", "four plan files directory")
	template := fs.String("template", "", "author template")
	persona := fs.String("persona", "", "identity contract")
	lock := fs.String("lockbox", "", "lockbox JSONL")
	out := fs.String("out", "", "new private output directory")
	if e := fs.Parse(args[1:]); e != nil {
		return e
	}
	if fs.NArg() != 0 || *plans == "" || *template == "" || *persona == "" || *lock == "" || *out == "" {
		return errors.New("all flags required")
	}
	if e := factory.RequirePrivateOutput(*out); e != nil {
		return e
	}
	if e := factory.RequirePrivateOutput(*plans); e != nil {
		return e
	}
	t, e := os.ReadFile(*template)
	if e != nil {
		return e
	}
	spec, e := os.ReadFile(*persona)
	if e != nil {
		return e
	}
	lb, e := lockbox(*lock)
	if e != nil {
		return e
	}
	var requests []request
	seen := map[string]bool{}
	for n := 1; n <= 4; n++ {
		p := filepath.Join(*plans, fmt.Sprintf("plan-w%d.json", n))
		raw, e := os.ReadFile(p)
		if e != nil {
			return e
		}
		var plan factory.Plan
		if e = json.Unmarshal(raw, &plan); e != nil {
			return e
		}
		if e = factory.VerifyP1EvalPlan(plan); e != nil {
			return e
		}
		for _, unit := range plan.Units {
			s := unit.Source
			if seen[s.SourceID] {
				return errors.New("duplicate source across plans")
			}
			seen[s.SourceID] = true
			passage := panel.Window(s.Text)
			prompt, e := panel.Render(string(t), s.SourceID, passage)
			if e != nil {
				return e
			}
			requests = append(requests, request{s.SourceID, s.SourceSHA256, s.P1Eval.SourceFamily, s.Topic, passage, prompt, panel.SHA(prompt), panel.SHA(string(t)), panel.SHA(string(raw))})
		}
	}
	if len(requests) == 0 {
		return errors.New("no requests")
	}
	candidates := panel.PersonaItems(panel.SHA(string(spec)))
	items := []panel.Item{}
	drops := []panel.Drop{}
	for _, v := range candidates {
		if panel.Duplicate(v, lb) || panel.Duplicate(v, items) {
			drops = append(drops, panel.Drop{ID: v.ID, Reasons: []string{"duplicate_or_near_duplicate"}})
		} else {
			items = append(items, v)
		}
	}
	if e = os.Mkdir(*out, 0700); e != nil {
		return e
	}
	for path, rows := range map[string]any{"requests.jsonl": requests, "persona.jsonl": items, "persona-drops.jsonl": drops} {
		if e = jsonl(filepath.Join(*out, path), rows); e != nil {
			return e
		}
	}
	fmt.Printf("requests=%d persona_candidates=%d persona_kept=%d persona_dropped=%d template_sha256=%s persona_sha256=%s\n", len(requests), len(candidates), len(items), len(drops), panel.SHA(string(t)), panel.SHA(string(spec)))
	return nil
}

// validate consumes completed model responses only; it never calls a model or
// promotes its mechanically filtered candidates to a final reference panel.
func validate(args []string) error {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	prepared := fs.String("prepared", "", "prepared request directory")
	plans := fs.String("plans", "", "original plan directory")
	template := fs.String("template", "", "original author template")
	persona := fs.String("persona", "", "original persona spec")
	responses := fs.String("responses", "", "JSONL of {id,response} records")
	lock := fs.String("lockbox", "", "lockbox JSONL")
	out := fs.String("out", "", "new private output directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 || *prepared == "" || *responses == "" || *lock == "" || *out == "" || *plans == "" || *template == "" || *persona == "" {
		return errors.New("validate requires --prepared --plans --template --persona --responses --lockbox --out")
	}
	for _, p := range []string{*prepared, *responses, *out, *plans} {
		if err := factory.RequirePrivateOutput(p); err != nil {
			return err
		}
	}
	// Reconstruct and compare each prepared request from the still-pinned P1 plans.
	t, err := os.ReadFile(*template)
	if err != nil {
		return err
	}
	spec, err := os.ReadFile(*persona)
	if err != nil {
		return err
	}
	expected := map[string]request{}
	for n := 1; n <= 4; n++ {
		raw, e := os.ReadFile(filepath.Join(*plans, fmt.Sprintf("plan-w%d.json", n)))
		if e != nil {
			return e
		}
		var p factory.Plan
		if e = json.Unmarshal(raw, &p); e != nil {
			return e
		}
		if e = factory.VerifyP1EvalPlan(p); e != nil {
			return e
		}
		for _, u := range p.Units {
			s := u.Source
			if _, ok := expected[s.SourceID]; ok {
				return errors.New("duplicate source across plans")
			}
			passage := panel.Window(s.Text)
			prompt, e := panel.Render(string(t), s.SourceID, passage)
			if e != nil {
				return e
			}
			expected[s.SourceID] = request{s.SourceID, s.SourceSHA256, s.P1Eval.SourceFamily, s.Topic, passage, prompt, panel.SHA(prompt), panel.SHA(string(t)), panel.SHA(string(raw))}
		}
	}
	reqs := map[string]request{}
	if err := eachLine(filepath.Join(*prepared, "requests.jsonl"), func(b []byte) error {
		var r request
		if err := json.Unmarshal(b, &r); err != nil {
			return err
		}
		if r.ID == "" || reqs[r.ID].ID != "" || r != expected[r.ID] {
			return errors.New("invalid prepared request")
		}
		reqs[r.ID] = r
		return nil
	}); err != nil {
		return err
	}
	if len(reqs) != len(expected) {
		return errors.New("prepared requests do not match plans")
	}
	lb, err := lockbox(*lock)
	if err != nil {
		return err
	}
	allowedPersona := map[string]panel.Item{}
	for _, i := range panel.PersonaItems(panel.SHA(string(spec))) {
		allowedPersona[i.ID] = i
	}
	var accepted []panel.Item
	if err = eachLine(filepath.Join(*prepared, "persona.jsonl"), func(b []byte) error {
		var i panel.Item
		if e := json.Unmarshal(b, &i); e != nil {
			return e
		}
		if i != allowedPersona[i.ID] || panel.Duplicate(i, lb) || panel.Duplicate(i, accepted) {
			return errors.New("persona input has duplicate")
		}
		accepted = append(accepted, i)
		return nil
	}); err != nil {
		return err
	}
	var drops []panel.Drop
	seen := map[string]bool{}
	err = eachLine(*responses, func(b []byte) error {
		var row struct {
			ID       string          `json:"id"`
			Response json.RawMessage `json:"response"`
		}
		if e := json.Unmarshal(b, &row); e != nil {
			return e
		}
		r, ok := reqs[row.ID]
		if !ok || seen[row.ID] {
			return fmt.Errorf("unknown or duplicate response %q", row.ID)
		}
		seen[row.ID] = true
		raw := row.Response
		if len(raw) > 0 && raw[0] == '"' {
			var text string
			if e := json.Unmarshal(raw, &text); e != nil {
				return e
			}
			raw = []byte(text)
		}
		pairs, e := panel.DecodePairs(raw)
		if e != nil {
			drops = append(drops, panel.Drop{ID: row.ID, Reasons: []string{"invalid_response_json_or_schema"}})
			return nil
		}
		for n, p := range pairs {
			id := fmt.Sprintf("%s-%02d", row.ID, n+1)
			existing := make([]panel.Item, 0, len(lb)+len(accepted))
			existing = append(existing, lb...)
			existing = append(existing, accepted...)
			item, drop := panel.Validate(id, r.Passage, r.SourceSHA, p, existing)
			if drop != nil {
				drops = append(drops, *drop)
			} else {
				accepted = append(accepted, item)
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	if err = os.Mkdir(*out, 0700); err != nil {
		return err
	}
	if err = jsonl(filepath.Join(*out, "candidates.jsonl"), accepted); err != nil {
		return err
	}
	if err = jsonl(filepath.Join(*out, "drops.jsonl"), drops); err != nil {
		return err
	}
	fmt.Printf("response_units=%d missing_units=%d candidates=%d drops=%d; candidates are not a verified final panel\n", len(seen), len(reqs)-len(seen), len(accepted), len(drops))
	return nil
}
func eachLine(path string, fn func([]byte) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 4096), 16*1024*1024)
	for sc.Scan() {
		if err = fn(sc.Bytes()); err != nil {
			return err
		}
	}
	return sc.Err()
}
