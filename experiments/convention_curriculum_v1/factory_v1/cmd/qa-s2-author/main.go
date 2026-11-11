// qa-s2-author sends Lead-audited shard 2 or shard 3 prompts, unchanged, to the configured Sabi route.
// Each prompt's SHA and its template's SHA are checked before any call; a persisted intent
// without a receipt is held, never silently retried. The critic is deferred to a later pass.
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
	"sync"
	"syscall"

	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
)

type request struct {
	UnitID      string `json:"unit_id"`
	Pool        string `json:"pool"`
	Lane        string `json:"lane"`
	Template    string `json:"template"`
	TemplateSHA string `json:"template_sha256"`
	Prompt      string `json:"prompt"`
	PromptSHA   string `json:"prompt_sha256"`
}
type receipt struct {
	UnitID        string              `json:"unit_id"`
	PromptSHA     string              `json:"prompt_sha256"`
	TemplateSHA   string              `json:"template_sha256"`
	RequestSetSHA string              `json:"request_set_sha256"`
	Endpoint      string              `json:"endpoint"`
	WireModel     string              `json:"wire_model"`
	Result        factory.ModelResult `json:"result"`
}

var safeID = regexp.MustCompile(`^s[23]-[rsp]-[a-z0-9-]+$`)

func load(path, factoryDir string) ([]request, string, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, "", e
	}
	tpl := map[string]string{}
	var rows []request
	seen := map[string]bool{}
	sc := bufio.NewScanner(bytes.NewReader(b))
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		var r request
		if e := json.Unmarshal(sc.Bytes(), &r); e != nil {
			return nil, "", e
		}
		if !safeID.MatchString(r.UnitID) || seen[r.UnitID] {
			return nil, "", fmt.Errorf("bad or duplicate unit id %q", r.UnitID)
		}
		seen[r.UnitID] = true
		if panel.SHA(r.Prompt) != r.PromptSHA {
			return nil, "", fmt.Errorf("%s: prompt SHA mismatch", r.UnitID)
		}
		if _, ok := tpl[r.Template]; !ok {
			t, e := os.ReadFile(filepath.Join(factoryDir, r.Template))
			if e != nil {
				return nil, "", e
			}
			tpl[r.Template] = panel.SHA(string(t))
		}
		if tpl[r.Template] != r.TemplateSHA {
			return nil, "", fmt.Errorf("%s: template %s changed since the audit", r.UnitID, r.Template)
		}
		rows = append(rows, r)
	}
	return rows, panel.SHA(string(b)), sc.Err()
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

func execute(root, setSHA, base, model string, r request, inv factory.ModelInvoker) (bool, error) {
	dir := filepath.Join(root, "units", r.UnitID)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return false, e
	}
	done := filepath.Join(dir, "receipt.json")
	if b, e := os.ReadFile(done); e == nil {
		var x receipt
		if json.Unmarshal(b, &x) != nil || x.UnitID != r.UnitID || x.PromptSHA != r.PromptSHA || x.RequestSetSHA != setSHA {
			return false, errors.New("receipt binding mismatch")
		}
		return true, nil
	} else if !errors.Is(e, os.ErrNotExist) {
		return false, e
	}
	data, _ := json.Marshal(map[string]string{"unit_id": r.UnitID, "prompt_sha256": r.PromptSHA, "template_sha256": r.TemplateSHA, "request_set_sha256": setSHA, "model": model, "endpoint": base})
	if e := writeNew(filepath.Join(dir, "intent.json"), append(data, '\n')); e != nil {
		return false, fmt.Errorf("intent already exists or cannot persist; held: %w", e)
	}
	_ = writeNew(filepath.Join(dir, "prompt.txt"), []byte(r.Prompt))
	req := factory.ModelRequest{Model: "local/w680-sabi-noema", Route: "local/w680-sabi", Family: "qwen", Role: "author", AuthorFamily: "qwen", AuthorModel: "local/w680-sabi-noema", Prompt: r.Prompt, WorkingDirectory: dir, SchemaPath: filepath.Join(dir, "schema.json"), ResponsePath: filepath.Join(dir, "response.json"), FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	result, e := inv.Invoke(context.Background(), req)
	if e != nil {
		msg, _ := json.Marshal(map[string]string{"error": e.Error(), "state": "held_unknown_or_failed"})
		_ = writeNew(filepath.Join(dir, "held.json"), append(msg, '\n'))
		return false, e
	}
	raw, e := json.Marshal(receipt{r.UnitID, r.PromptSHA, r.TemplateSHA, setSHA, base, model, result})
	if e != nil {
		return false, e
	}
	return false, writeNew(done, append(raw, '\n'))
}

func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, "qa-s2-author:", e)
		os.Exit(1)
	}
}

func run() error {
	requests := flag.String("requests", "", "Lead-audited requests JSONL")
	factoryDir := flag.String("factory-dir", "", "factory_v1 directory holding the audited templates")
	root := flag.String("out-root", "", "private run root")
	slots := flag.Int("slots", 4, "concurrent Sabi calls")
	check := flag.Bool("check", false, "verify the request set and exit without calls")
	flag.Parse()
	if *requests == "" || *factoryDir == "" || (*root == "" && !*check) || flag.NArg() != 0 || *slots < 1 || *slots > 8 {
		return errors.New("requires --requests --factory-dir --out-root")
	}
	rows, sha, e := load(*requests, *factoryDir)
	if e != nil {
		return e
	}
	fmt.Printf("units=%d request_set_sha256=%s\n", len(rows), sha)
	if *check {
		return nil
	}
	base, model := os.Getenv("T64_SABI_BASE"), os.Getenv("T64_SABI_MODEL")
	if base == "" || model == "" {
		return errors.New("set T64_SABI_BASE and T64_SABI_MODEL from the live Sabi profile")
	}
	if e := os.Setenv("T64_SABI_SLOTS", fmt.Sprint(*slots)); e != nil {
		return e
	}
	if e = factory.RequirePrivateOutput(*root); e != nil {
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
	jobs := make(chan request)
	var wg sync.WaitGroup
	var mu sync.Mutex
	held, skipped := 0, 0
	inv := factory.LocalChatInvoker{PoolDir: factory.DefaultLocalPool, SabiBase: base}
	for i := 0; i < *slots; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := range jobs {
				old, e := execute(*root, sha, base, model, r, inv)
				mu.Lock()
				switch {
				case e != nil:
					held++
					fmt.Printf("%s held: %v\n", r.UnitID, e)
				case old:
					skipped++
				default:
					fmt.Printf("%s complete\n", r.UnitID)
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
	fmt.Printf("units=%d held=%d already_done=%d request_set_sha256=%s\n", len(rows), held, skipped, sha)
	if held > 0 {
		return errors.New("one or more units held")
	}
	return nil
}
