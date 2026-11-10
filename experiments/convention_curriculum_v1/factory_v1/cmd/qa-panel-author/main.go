// qa-panel-author sends pre-bound evaluation prompts to the configured Sabi route.
// A persisted intent without a receipt is held, never silently retried.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"

	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

const templateSHA = "9bd792851b0db32a366301634fe231994b81208e6c3cef9791d42bcb904c929b"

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
	Document     string `json:"document,omitempty"`
	Start        int    `json:"start_byte,omitempty"`
	End          int    `json:"end_byte,omitempty"`
}
type receipt struct {
	ID            string              `json:"id"`
	PromptSHA     string              `json:"prompt_sha256"`
	RequestSetSHA string              `json:"request_set_sha256"`
	Result        factory.ModelResult `json:"result"`
}

var safeID = regexp.MustCompile(`^g1-[0-9]+$`)

func secondWindow(text string) (string, int, int) {
	first := panel.Window(text)
	if len(strings.Fields(text)) <= 700 || len(first) >= len(text) {
		return "", 0, 0
	}
	start := len(first)
	second := panel.Window(text[start:])
	if len(strings.Fields(second)) == 0 {
		return "", 0, 0
	}
	return second, start, start + len(second)
}

func buildExpected(plans, template string, extra bool) (map[string]request, error) {
	t, e := os.ReadFile(template)
	if e != nil {
		return nil, e
	}
	if panel.SHA(string(t)) != templateSHA {
		return nil, errors.New("template differs from audited template")
	}
	expected := map[string]request{}
	for n := 1; n <= 4; n++ {
		b, e := os.ReadFile(filepath.Join(plans, fmt.Sprintf("plan-w%d.json", n)))
		if e != nil {
			return nil, e
		}
		var p factory.Plan
		if e = json.Unmarshal(b, &p); e != nil {
			return nil, e
		}
		if e = factory.VerifyP1EvalPlan(p); e != nil {
			return nil, e
		}
		for _, u := range p.Units {
			s := u.Source
			if !safeID.MatchString(s.SourceID) || expected[s.SourceID].ID != "" {
				return nil, errors.New("duplicate or invalid source")
			}
			passage := panel.Window(s.Text)
			id := s.SourceID
			start, end := 0, 0
			document := ""
			if extra {
				passage, start, end = secondWindow(s.Text)
				if passage == "" {
					continue
				}
				document = s.SourceID
				id += "-w2"
			}
			prompt, e := panel.Render(string(t), id, passage)
			if e != nil {
				return nil, e
			}
			expected[id] = request{ID: id, SourceSHA: s.SourceSHA256, SourceFamily: s.P1Eval.SourceFamily, Topic: s.Topic, Passage: passage, Prompt: prompt, PromptSHA: panel.SHA(prompt), TemplateSHA: templateSHA, PlanSHA: panel.SHA(string(b)), Document: document, Start: start, End: end}
		}
	}
	return expected, nil
}
func verify(plans, path, template string, extra bool) ([]request, string, error) {
	expected, e := buildExpected(plans, template, extra)
	if e != nil {
		return nil, "", e
	}
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, "", e
	}
	hash := panel.SHA(string(b))
	var rows []request
	seen := map[string]bool{}
	sc := bufio.NewScanner(bytes.NewReader(b))
	sc.Buffer(make([]byte, 4096), 16*1024*1024)
	for sc.Scan() {
		var r request
		if e = json.Unmarshal(sc.Bytes(), &r); e != nil {
			return nil, "", e
		}
		if seen[r.ID] || r != expected[r.ID] {
			return nil, "", errors.New("request differs from audited plan or template")
		}
		seen[r.ID] = true
		rows = append(rows, r)
	}
	if e = sc.Err(); e != nil {
		return nil, "", e
	}
	if (!extra && len(rows) != 240) || len(rows) != len(expected) {
		return nil, "", errors.New("audited request count mismatch")
	}
	return rows, hash, nil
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
func execute(root, setSHA string, r request, inv factory.ModelInvoker) error {
	dir := filepath.Join(root, "units", r.ID)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return e
	}
	intent := filepath.Join(dir, "intent.json")
	done := filepath.Join(dir, "receipt.json")
	if b, e := os.ReadFile(done); e == nil {
		var x receipt
		if json.Unmarshal(b, &x) != nil || x.ID != r.ID || x.PromptSHA != r.PromptSHA || x.RequestSetSHA != setSHA {
			return errors.New("receipt binding mismatch")
		}
		return nil
	} else if !errors.Is(e, os.ErrNotExist) {
		return e
	}
	data, _ := json.Marshal(map[string]string{"id": r.ID, "prompt_sha256": r.PromptSHA, "request_set_sha256": setSHA, "model": "w680/sabi-noema-native", "endpoint": "http://10.0.0.101:19129/v1"})
	if e := writeNew(intent, append(data, '\n')); e != nil {
		return fmt.Errorf("intent already exists or cannot persist; held: %w", e)
	}
	req := factory.ModelRequest{Model: "local/w680-sabi-noema", Route: "local/w680-sabi", Family: "qwen", Role: "author", AuthorFamily: "qwen", AuthorModel: "local/w680-sabi-noema", Prompt: r.Prompt, WorkingDirectory: dir, SchemaPath: filepath.Join(dir, "schema.json"), ResponsePath: filepath.Join(dir, "response.json"), FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	result, e := inv.Invoke(context.Background(), req)
	if e != nil {
		msg, _ := json.Marshal(map[string]string{"error": e.Error(), "state": "held_unknown_or_failed"})
		_ = writeNew(filepath.Join(dir, "held.json"), append(msg, '\n'))
		return e
	}
	x := receipt{r.ID, r.PromptSHA, setSHA, result}
	raw, e := json.Marshal(x)
	if e != nil {
		return e
	}
	return writeNew(done, append(raw, '\n'))
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "qa-panel-author:", e)
		os.Exit(1)
	}
}
func run() error {
	plans := flag.String("plans", "", "pinned P1 plan directory")
	requests := flag.String("requests", "", "audited requests JSONL")
	template := flag.String("template", "", "audited template")
	root := flag.String("out-root", "", "new private run root")
	extra := flag.Bool("extra", false, "use second non-overlapping windows")
	prepare := flag.Bool("prepare-extra", false, "write deterministic extra request set")
	flag.Parse()
	if *plans == "" || *requests == "" || *template == "" || (!*prepare && *root == "") || flag.NArg() != 0 {
		return errors.New("requires --plans --requests --template --out-root")
	}
	paths := []string{*plans, *requests}
	if !*prepare {
		paths = append(paths, *root)
	}
	for _, p := range paths {
		if e := factory.RequirePrivateOutput(p); e != nil {
			return e
		}
	}
	if os.Getenv("T64_SABI_BASE") != "" && os.Getenv("T64_SABI_BASE") != "http://10.0.0.101:19129/v1" {
		return errors.New("wrong Sabi endpoint")
	}
	if os.Getenv("T64_SABI_MODEL") != "" && os.Getenv("T64_SABI_MODEL") != "w680/sabi-noema-native" {
		return errors.New("wrong Sabi model")
	}
	if e := os.Setenv("T64_SABI_SLOTS", "4"); e != nil {
		return e
	}
	if *prepare {
		expected, err := buildExpected(*plans, *template, true)
		if err != nil {
			return err
		}
		keys := make([]string, 0, len(expected))
		for id := range expected {
			keys = append(keys, id)
		}
		sort.Strings(keys)
		var buf bytes.Buffer
		enc := json.NewEncoder(&buf)
		for _, id := range keys {
			if err := enc.Encode(expected[id]); err != nil {
				return err
			}
		}
		if err := writeNew(*requests, buf.Bytes()); err != nil {
			return err
		}
		fmt.Printf("extra_windows=%d\n", len(keys))
		return nil
	}
	rows, sha, e := verify(*plans, *requests, *template, *extra)
	if e != nil {
		return e
	}
	if e = os.MkdirAll(*root, 0700); e != nil {
		return e
	}
	lock, e := os.OpenFile(filepath.Join(*root, "run.lock"), os.O_CREATE|os.O_RDWR, 0600)
	if e != nil {
		return e
	}
	defer lock.Close()
	if e = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); e != nil {
		return errors.New("another author owns run root")
	}
	defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
	jobs := make(chan request)
	var wg sync.WaitGroup
	var mu sync.Mutex
	failed := 0
	inv := factory.LocalChatInvoker{PoolDir: factory.DefaultLocalPool}
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := range jobs {
				e := execute(*root, sha, r, inv)
				mu.Lock()
				if e != nil {
					failed++
					fmt.Printf("%s held: %v\n", r.ID, e)
				} else {
					fmt.Printf("%s complete\n", r.ID)
				}
				mu.Unlock()
			}
		}()
	}
	for _, r := range rows {
		jobs <- r
	}
	close(jobs)
	wg.Wait()
	fmt.Printf("units=%d held=%d request_set_sha256=%s\n", len(rows), failed, sha)
	if failed > 0 {
		return errors.New("one or more units held")
	}
	return nil
}
